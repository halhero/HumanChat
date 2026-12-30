"""MCP startup belongs to the running instance, not the settings form or tool count."""

import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

import human_chat.mcp_provider as mcp
from human_chat import tool_resources
from human_chat.api.app import create_api
from human_chat.config import Settings
from human_chat.mcp_config import McpServerConfig
from human_chat.tool_registry import ToolRegistry
from tests.application_settings import isolated_settings


def _service(enabled=True):
    return McpServerConfig(enabled=enabled, connection={"transport": "stdio", "command": "unused", "args": []})


@pytest.mark.parametrize("enabled,disabled", [(False, False), (True, False), (True, True)])
def test_no_discovery_paths_do_not_open_bridge(tmp_path, monkeypatch, enabled, disabled):
    path = tmp_path / "servers.json"
    rows = []
    if enabled:
        servers = {"off": _service(False).model_dump()} if disabled else {}
        path.write_text(json.dumps({"servers": servers}))
        if disabled:
            rows.append({"name": "off", "status": "disabled", "reason": None})
    monkeypatch.setattr(tool_resources, "McpAsyncBridge", pytest.fail)
    monkeypatch.setattr("human_chat.local_tool_discovery.select_powershell", lambda *_: None)
    startup = mcp.McpStartup()
    with tool_resources.open_tool_registry(Settings(mcp_enabled=enabled, mcp_config_path=path), startup):
        assert startup.snapshot() == {"enabled": enabled, "services": rows}


def test_instance_reports_failures_without_waiting_for_sibling_or_reloading(tmp_path, monkeypatch, caplog):
    settings = isolated_settings(tmp_path)
    config = tmp_path / "mcp.json"
    settings.mcp_config_path = config
    settings.mcp_enabled = True
    config.write_text(json.dumps({"servers": {
        name: _service(name != "off").model_dump() for name in ("slow", "bad", "off", "empty")
    }}))
    secret = "fixture-private"
    release = threading.Event()
    calls = []
    resolve = mcp.resolve_mcp_connection

    def connect(name, *args, **kwargs):
        if name == "bad":
            raise RuntimeError(secret)
        return resolve(name, *args, **kwargs)

    async def discover(self, name, *_):
        calls.append(name)
        if name == "slow":
            await asyncio.to_thread(release.wait, 10)
        return []

    monkeypatch.setattr(mcp, "resolve_mcp_connection", connect)
    monkeypatch.setattr(mcp.McpToolProvider, "_discover_tools", discover)
    monkeypatch.setattr("human_chat.local_tool_discovery.select_powershell", lambda *_: None)
    api = create_api(settings, env_path=tmp_path / ".env")
    with TestClient(api, base_url="http://localhost", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/settings/start").is_success
        monkeypatch.setattr(api.state.settings_editor, "reload", pytest.fail)
        monkeypatch.setattr(tool_resources, "load_mcp_config", pytest.fail)

        def wait_states(slow):
            deadline = time.monotonic() + 5
            while True:
                response = client.get("/api/v1/settings/mcp-status")
                assert response.is_success and secret not in response.text
                rows = response.json()["services"]
                assert [r["name"] for r in rows] == ["slow", "bad", "off", "empty"]
                if [r["status"] for r in rows] == [slow, "failed", "disabled", "success"]:
                    assert [r["reason"] for r in rows] == [None, "连接配置无法解析", None, None]
                    return
                assert time.monotonic() < deadline, rows
                time.sleep(0.02)

        try:
            wait_states("starting")
        finally:
            release.set()
        wait_states("success")
        assert sorted(calls) == ["empty", "slow"]
    assert secret not in caplog.text


@pytest.mark.parametrize("fault", ["adapter", "timeout", "registration"])
def test_failed_startup_keeps_disabled_rows_and_redacts_details(monkeypatch, caplog, fault):
    startup = mcp.McpStartup()
    startup.configure({"off": _service(False), "a": _service(), "b": _service()})
    calls = []
    registry = ToolRegistry()

    def unavailable(*_):
        raise mcp.McpDependencyError("private-test-value")

    async def discover(self, name, *_):
        calls.append(name)
        if fault == "timeout":
            raise TimeoutError("private-test-value")
        return []

    async def retry(seconds):
        assert seconds == 10

    if fault == "adapter":
        monkeypatch.setattr(mcp, "_load_mcp_client_class", unavailable)
    if fault == "registration":
        monkeypatch.setattr(registry, "register_many", unavailable)
    monkeypatch.setattr(mcp.McpToolProvider, "_discover_tools", discover)
    monkeypatch.setattr(mcp.asyncio, "sleep", retry)
    provider = mcp.McpToolProvider(Settings(), None, concurrency=1, environment={})
    asyncio.run(provider.publish(registry, {"a": _service(), "b": _service()}, startup))
    off, a, b = startup.snapshot()["services"]
    assert off["status"] == "disabled" and off["reason"] is None
    assert a["status"] == b["status"] == "failed"
    assert a["reason"] == b["reason"] == {
        "adapter": "MCP 适配器不可用", "timeout": "连接超时", "registration": "工具注册失败",
    }[fault]
    assert len(calls) == {"adapter": 0, "timeout": 4, "registration": 2}[fault]
    assert "private-test-value" not in caplog.text
