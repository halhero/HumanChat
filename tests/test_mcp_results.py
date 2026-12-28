"""Exercise the address client over loopback and inspect the next actual agent request."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
from mcp.types import CallToolResult, TextContent, Tool

from human_chat.config import Settings
from human_chat.mcp_config import McpServerConfig
from human_chat.mcp_provider import McpAsyncBridge, McpToolProvider
from human_chat.tool_registry import ToolRegistry
from tests.test_execution_calls import _call, _run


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
                bridge.run(provider.publish(registry, {"docs": config}), timeout=12, operation="discovery")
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
