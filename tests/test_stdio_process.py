"""Exercise the real stdio process, SDK, approval and cleanup without MXC."""

import asyncio
import ctypes
import json
import sys
import time
from pathlib import Path

import pytest
from langgraph.runtime import RunControl

from human_chat.config import Settings
from human_chat.conversation.interactions import TurnInteractions
from human_chat.conversation.models import ConversationTurn
from human_chat.mcp_config import McpServerConfig
from human_chat.mcp_provider import McpAsyncBridge, McpStartup, McpToolProvider
from human_chat.session_workspace import create_workspace
from human_chat.tool_registry import ToolRegistry
from human_chat.tool_resources import open_tool_registry
from tests.test_execution_calls import _call, _run


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows executable and process handles")


PEER = r"""
import json,os,sys,time
from pathlib import Path
folder = Path(sys.argv[1])
report = folder / (str(time.time_ns()) + ".json")
temps = {key: os.environ[key] for key in ("TEMP", "TMP", "TMPDIR")}
for key, path in temps.items():
    (Path(path) / key).write_bytes(b"temporary")
data = dict(pid=os.getpid(), started=time.monotonic(), tmp=temps["TMPDIR"], temps=temps,
            cwd=os.getcwd(), service=os.environ["INSTANCE"],
            visible=os.getenv("UNRELATED"), requests=[])

def record():
    report.write_text(json.dumps(data), encoding="utf-8")
record()
if os.getenv("FAIL_FIRST") and not (folder / "retry").exists():
    (folder / "retry").touch()
    sys.exit(1)
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    data["requests"].append(method)
    record()
    if method == "initialize":
        result = {"protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name":"fixture", "version":"1"}}
    elif method == "tools/list":
        if os.getenv("STALL"):
            (folder / "waiting").touch()
            time.sleep(40)
        result = {"tools": [{"name":"echo.text", "description":"Echo text", "annotations":{"readOnlyHint":True},
                             "inputSchema":{"type":"object","properties":{"value":{"type":"string"}},
                                            "required":["value"]}}]}
    elif method == "tools/call":
        assert request["params"]["name"] == "echo.text"
        value = request["params"]["arguments"]["value"]
        data["value"] = value
        record()
        if value == "hang":
            time.sleep(40)
        result = {"content":[{"type":"text","text":value}], "structuredContent":{"pid":os.getpid()}}
    else:
        raise ValueError(method)
    print(json.dumps({"id":request["id"],"jsonrpc":"2.0","result":result}),flush=True)
"""


def _server(folder, *, env=None, timeout=10):
    return McpServerConfig(
        connection={"transport": "stdio", "command": sys.executable, "args": [
            "-I", "-S", "-u", "-c", PEER, str(folder),
        ], "env": {"INSTANCE": "one", **(env or {})}},
        default_policy={"requires_confirmation": False}, tool_timeout_seconds=timeout,
    )


def _records(folder):
    return [json.loads(path.read_text(encoding="utf-8")) for path in folder.glob("*.json")]


def _check_released(reports, count):
    assert len(reports) == count and len({r["tmp"] for r in reports}) == count
    for key in ("TEMP", "TMP", "TMPDIR"):
        paths = {Path(r["temps"][key]) for r in reports}
        assert len(paths) == count and not any(path.exists() for path in paths)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    for report in reports:
        process = kernel.OpenProcess(0x00100000, False, report["pid"])
        if process:
            try:
                assert kernel.WaitForSingleObject(ctypes.c_void_p(process), 0) == 0
            finally:
                kernel.CloseHandle(ctypes.c_void_p(process))
        else:
            assert ctypes.get_last_error() == 87  # No such PID.


async def _decide(registry, work, name, key, decision):
    events = asyncio.Queue()
    turn = ConversationTurn(key, "one", control=RunControl())
    reviews = turn.interactions = TurnInteractions(turn, events)
    task = asyncio.create_task(asyncio.to_thread(
        _run, registry, work, [_call(key, name, value=key)], reviews.request_approval,
        check_start=reviews.check_start,
    ))
    try:
        event = await asyncio.wait_for(events.get(), 8)
        assert event.type == "review.updated"
        item, = event.data["items"]
        reviews.submit(item["item_id"], {"decision": decision})
        replies, _ = await task
        assert replies[key].status == ("success" if decision == "approve" else "error")
        if decision == "approve":
            assert replies[key].content[0]["text"] == key
    finally:
        reviews.close()


def test_real_discovery_and_each_approval_without_mxc(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setenv("UNRELATED", "not inherited")
    monkeypatch.setenv("PATH", str(tmp_path))
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"servers": {"docs": _server(reports).model_dump()}}), encoding="utf-8")
    work = create_workspace("one")
    startup = McpStartup()
    with open_tool_registry(Settings(mcp_enabled=True, mcp_config_path=config), startup) as registry:
        deadline = time.monotonic() + 15
        while not (entries := [e for e in registry.registrations() if e.source == "mcp:docs"]):
            assert time.monotonic() < deadline, "discovery did not publish"
            time.sleep(0.02)
        entry, = entries
        assert entry.original_name == "echo.text" and entry.name.startswith("docs_echo_text__")
        assert entry.policy.requires_confirmation and entry.execution_mode == "mcp_stdio"
        _check_released(_records(reports), 1)
        for key, decision, expected in [("A", "approve", 2), ("B", "reject", 2), ("C", "approve", 3)]:
            asyncio.run(_decide(registry, work, entry.name, key, decision))
            _check_released(_records(reports), expected)
        assert startup.snapshot() == {"enabled": True, "services": [
            {"name": "docs", "status": "success", "reason": None},
        ]}
        records = _records(reports)
        assert sorted(r.get("value", "") for r in records) == ["", "A", "C"]
        for r in records:
            assert r["requests"].count("tools/call") == int("value" in r)
            assert r["cwd"] == str(tmp_path) and r["visible"] is None


def test_real_retry_and_sibling_use_fresh_connections(tmp_path):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    settings = Settings(mcp_config_path=tmp_path / "mcp.json")
    other = tmp_path / "second"
    other.mkdir()
    second = _server(reports_dir, env={"INSTANCE": "two"})
    second.connection["command"] = str(Path(sys.base_prefix) / "python.exe")
    second.connection["cwd"] = str(other)
    bridge = McpAsyncBridge()
    try:
        registry = ToolRegistry()
        provider = McpToolProvider(settings, bridge, concurrency=2, environment={})
        first = _server(reports_dir, env={"FAIL_FIRST": "1"})
        servers = {"docs": first, "retry": second}
        startup = McpStartup()
        startup.configure(servers)
        bridge.run(provider.publish(registry, servers, startup), timeout=30, operation="publish")
        assert {e.source for e in registry.registrations()} == {"mcp:docs", "mcp:retry"}
        assert startup.snapshot()["services"][0]["status"] == "success"
        reports = _records(reports_dir)
        _check_released(reports, 3)
        first, retry = sorted(r["started"] for r in reports if r["service"] == "one")
        assert retry - first >= 10
        assert sorted((r["service"], r["cwd"], len(r["requests"])) for r in reports) == [
            ("one", str(tmp_path), 0), ("one", str(tmp_path), 2), ("two", str(other), 2),
        ]
        entry, = [e for e in registry.registrations() if e.source == "mcp:docs"]
        for key in ("A", "C"):
            result, _ = _run(registry, tmp_path, [_call(key, entry.name, value=key)], lambda _: "approve")
            assert result[key].status == "success"
        records = _records(reports_dir)
        _check_released(records, 5)
        assert len([r for r in records if r["service"] == "one"]) == 4
        assert sorted(r["value"] for r in records if "value" in r) == ["A", "C"]
    finally:
        bridge.close()


def test_real_timeout_and_discovery_cancel_do_not_leave_service(tmp_path):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    settings = Settings(mcp_config_path=tmp_path / "mcp.json")
    bridge = McpAsyncBridge()
    try:
        registry = ToolRegistry()
        provider = McpToolProvider(settings, bridge, concurrency=1, environment={})
        startup = McpStartup()
        servers = {"docs": _server(reports_dir, timeout=2)}
        startup.configure(servers)
        bridge.run(provider.publish(registry, servers, startup),
                   timeout=12, operation="publish")
        entry, = registry.registrations()
        result, _ = _run(registry, tmp_path, [_call("slow", entry.name, value="hang")], lambda _: "approve")
        assert result["slow"].status == "error" and "超时" in result["slow"].content
        assert startup.snapshot()["services"][0]["status"] == "success"
        reports = _records(reports_dir)
        assert any(r.get("value") == "hang" for r in reports)
        _check_released(reports, 2)

        async def cancel():
            servers = {"waiting": _server(reports_dir, env={"STALL": "1"})}
            task = asyncio.create_task(provider.publish(registry, servers, McpStartup()))
            while not (reports_dir / "waiting").exists():
                await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        bridge.run(cancel(), timeout=12, operation="cancel discovery")
        assert registry.registrations() == (entry,)
        _check_released(_records(reports_dir), 3)
    finally:
        bridge.close()
