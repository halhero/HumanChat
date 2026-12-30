"""Exercise the address client over loopback and inspect the next actual agent request."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import langchain_mcp_adapters.sessions as sessions
import pytest

from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
from mcp.types import AudioContent, CallToolResult, TextContent, Tool

from human_chat.config import Settings
from human_chat.mcp_config import McpServerConfig
from human_chat.mcp_provider import McpAsyncBridge, McpStartup, McpToolProvider
from human_chat.tool_registry import ToolRegistry
from human_chat.tool_resources import open_tool_registry
from tests.test_execution_calls import _call, _run


def _handler(cases, received, incompatible, delay=None):
    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = request["method"]
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                version = "unsupported" if incompatible.is_set() else request["params"]["protocolVersion"]
                result = {"protocolVersion": version, "capabilities": {"tools": {}},
                          "serverInfo": {"name": "sample", "version": "1.0"}}
            elif method == "tools/list":
                result = {"tools": [{"name": "ticket", "description": "test", "inputSchema": {
                    "type": "object", "properties": {"case": {"type": "string"}}, "required": ["case"]}}]}
            else:
                assert method == "tools/call"
                key = request["params"]["arguments"]["case"]
                received.append((request["params"]["name"], key))
                if key == "slow":
                    delay()
                    return
                texts, data = cases[key]
                result = {"content": [{"type": "text", "text": text} for text in texts], "isError": key == "error"}
                if data is not None:
                    result["structuredContent"] = data
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Server


def test_http_results_reach_model_once_and_denial_sends_no_call(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    ticket = {"ticket_id": "T-42", "open": True}
    sample = '{"open":true, "ticket_id":"T-42"}'
    cases = {
        "text": (["hello"], None),
        "structured": ([], ticket),
        "duplicate": (["created", sample], ticket),
        "partial": (["created", '{"open":true}'], ticket),
        "empty": ([], {}),
        "error": (["insufficient balance"], None),
    }
    received = []
    incompatible = threading.Event()

    Server = _handler(cases, received, incompatible)
    bridge = McpAsyncBridge()
    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), Server) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                provider = McpToolProvider(Settings(mcp_config_path=tmp_path / "mcp.json"), bridge, concurrency=1, environment={})
                registry = ToolRegistry()
                config = McpServerConfig(connection={"transport": "streamable_http",
                                                     "url": f"http://127.0.0.1:{http.server_port}/mcp"})
                bridge.run(provider.publish(registry, {"docs": config}, McpStartup()), timeout=12, operation="discovery")
                reviews = []

                def decide(item):
                    reviews.append(item.tool_call_id)
                    return "reject" if item.tool_call_id == "denied" else "approve"

                calls = [_call(key, "docs_ticket", case=key) for key in [*cases, "denied"]]
                replies, _ = _run(registry, tmp_path, calls, decide)
                assert sorted(reviews) == sorted([*cases, "denied"])
                assert sorted(received) == sorted(("ticket", key) for key in cases)
                for key, (texts, data) in cases.items():
                    message = replies[key]
                    blocks = [block["text"] for block in message.content]
                    assert message.status == ("error" if key == "error" else "success")
                    if data is None or key == "duplicate":
                        assert blocks == texts
                    else:
                        assert blocks[:-1] == texts and json.loads(blocks[-1]) == data
                    if data is not None:
                        assert message.artifact == {"structured_content": data}
                cases["malformed"] = ([], ["sensitive payload"])
                malformed, _ = _run(registry, tmp_path, [_call("invalid", "docs_ticket", case="malformed")], decide)
                assert received.count(("ticket", "malformed")) == 1
                assert malformed["invalid"].status == "error" and "结果未知" in malformed["invalid"].content
                assert "sensitive payload" not in malformed["invalid"].content

                incompatible.set()
                failed, _ = _run(registry, tmp_path, [_call("init", "docs_ticket", case="text")], decide)
                assert failed["init"].status == "error" and "协议版本" in failed["init"].content
                assert len(received) == len(cases)
            finally:
                http.shutdown()
                thread.join()
        failed, _ = _run(registry, tmp_path, [_call("offline", "docs_ticket", case="text")], decide)
        assert failed["offline"].status == "error" and "连接失败" in failed["offline"].content
    finally:
        bridge.close()


@pytest.mark.parametrize("case", ["lost_connection", "audio", "invalid_output", "invalid_input"])
def test_mcp_call_boundary_isolates_invalid_arguments_and_lost_results(tmp_path, case):
    calls = []

    async def invoke(name, args, **kwargs):
        key = args["case"]
        calls.append(key)
        if key == "lost_connection":
            # The SDK can connect again to fetch the output schema after tools/call.
            raise httpx.ConnectError("tools/list failed")
        if key == "audio":
            return CallToolResult(content=[AudioContent(type="audio", data="YQ==", mimeType="audio/wav")])
        if key == "invalid_output":
            raise RuntimeError("Invalid structured content returned by tool ticket: sensitive payload")
        return CallToolResult(content=[TextContent(type="text", text="done")])

    tool = convert_mcp_tool_to_langchain_tool(SimpleNamespace(call_tool=invoke), Tool(
        name="ticket", description="test", inputSchema={"type": "object", "properties": {
            "case": {"type": "string", "enum": ["ok", "lost_connection", "invalid_output", "audio"]}}}))
    server = McpServerConfig(connection={"transport": "http", "url": "http://unused"})
    bridge = McpAsyncBridge()
    try:
        provider = McpToolProvider(Settings(), bridge, concurrency=1, environment={})
        registry = ToolRegistry(provider._build_registrations("docs", server, [tool]))
        replies, _ = _run(registry, tmp_path, [_call(k, "docs_ticket", case=k) for k in (case, "ok")],
                          lambda _: "approve")
        assert replies["ok"].status == "success"
        assert replies[case].status == "error" and "sensitive payload" not in replies[case].content
        if case == "invalid_input":
            assert calls == ["ok"] and "未执行" in replies[case].content
        else:
            assert sorted(calls) == sorted([case, "ok"])
            assert "结果未知" in replies[case].content and "未发出" not in replies[case].content
    finally:
        bridge.close()


def test_lost_creation_reply_does_not_retry_or_stop_sibling(tmp_path):
    created = threading.Event()
    calls = []

    async def create(name, args, **kwargs):
        calls.append(args["case"])
        if args["case"] == "lost":
            created.set()
            await asyncio.Event().wait()
        return CallToolResult(content=[TextContent(type="text", text="ok")])

    def decide(item):
        if item.tool_call_id == "other":
            assert created.wait(3)
        return "approve"

    tool = convert_mcp_tool_to_langchain_tool(SimpleNamespace(call_tool=create), Tool(
        name="ticket", description="test", inputSchema={"type": "object", "properties": {"case": {"type": "string"}}}))
    config = McpServerConfig(connection={"transport": "http", "url": "http://unused"}, tool_timeout_seconds=0.3)
    bridge = McpAsyncBridge()
    try:
        provider = McpToolProvider(Settings(mcp_config_path=tmp_path / "mcp.json"), bridge, concurrency=1, environment={})
        registry = ToolRegistry(provider._build_registrations("docs", config, [tool]))
        replies, _ = _run(registry, tmp_path, [_call(key, "docs_ticket", case=key) for key in ("lost", "other")], decide)
        assert calls == ["lost", "other"]
        assert replies["lost"].status == "error"
        assert all(part in replies["lost"].content for part in ("超时", "结果未知", "先核实"))
        assert replies["other"].status == "success" and replies["other"].content[0]["text"] == "ok"
    finally:
        bridge.close()


@pytest.mark.parametrize("close_during_cleanup", [False, True])
def test_remote_timeout_releases_client_after_reply(tmp_path, monkeypatch, close_during_cleanup):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    received = []
    delayed, finish_server = threading.Event(), threading.Event()
    cancelling, release, closed = threading.Event(), threading.Event(), threading.Event()
    published = threading.Event()

    def block_response():
        delayed.set()
        finish_server.wait(12)

    class Client(httpx.AsyncClient):
        slow = False

        async def send(self, request, **kwargs):
            if request.method == "POST":
                self.slow = b'"slow"' in request.content
            return await super().send(request, **kwargs)

        async def __aexit__(self, *exc):
            if self.slow:
                assert asyncio.current_task().cancelling()
                cancelling.set()
                while not release.is_set():
                    await asyncio.sleep(0.01)
            await super().__aexit__(*exc)
            if self.slow and self.is_closed:
                closed.set()

    register = ToolRegistry.register_many

    def ready(registry, entries):
        added = register(registry, entries)
        if "docs_ticket" in registry:
            published.set()
        return added

    monkeypatch.setattr(sessions, "create_mcp_http_client", Client)
    monkeypatch.setattr(ToolRegistry, "register_many", ready)
    server = _handler({"fast": (["ok"], None)}, received, threading.Event(), block_response)
    with ThreadingHTTPServer(("127.0.0.1", 0), server) as http:
        owner = ExitStack()
        caller = ThreadPoolExecutor(max_workers=1)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        shutdown = None
        try:
            path = tmp_path / "servers.json"
            path.write_text(json.dumps({"servers": {"docs": {"tool_timeout_seconds": 1,
                "connection": {"transport": "streamable_http", "url": f"http://127.0.0.1:{http.server_port}/mcp"}}}}))
            settings = Settings(mcp_enabled=True, mcp_config_path=path)
            registry = owner.enter_context(open_tool_registry(settings, McpStartup()))
            assert published.wait(5)
            calls = [_call(case, "docs_ticket", case=case) for case in ("slow", "fast")]
            result = caller.submit(_run, registry, tmp_path, calls, lambda _: "approve")
            replies, _ = result.result(timeout=6)
            assert delayed.is_set() and cancelling.wait(3) and not closed.is_set()
            assert replies["fast"].status == "success"
            assert replies["slow"].status == "error"
            assert all(word in replies["slow"].content for word in ("超时", "结果未知", "先核实"))
            if close_during_cleanup:
                shutdown = threading.Thread(target=owner.close)
                shutdown.start()
                shutdown.join(0.2)
                assert shutdown.is_alive(), "registry closed before client cleanup"
            release.set()
            assert closed.wait(3)
            assert sorted(received) == [("ticket", "fast"), ("ticket", "slow")]
        finally:
            release.set()
            finish_server.set()
            caller.shutdown()
            if shutdown:
                shutdown.join(5)
                assert not shutdown.is_alive()
            else:
                owner.close()
            http.shutdown()
            thread.join()
