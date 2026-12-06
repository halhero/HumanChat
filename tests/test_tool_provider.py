import asyncio
import sys
import threading
from importlib import import_module

import pytest
from langchain_core.tools import tool

import human_chat.mcp_provider as mcp
import human_chat.local_tool_provider as local_provider
from human_chat.local_tool_provider import discover_local_tools
from human_chat.mcp_config import McpConfig, McpServerConfig
from human_chat.mcp_provider import McpAsyncBridge
from human_chat.tool_provider import (
    ToolPolicy,
    RegisteredTool,
    ToolRegistry,
)


@tool("demo_tool")
def demo_tool(value: str) -> str:
    """Return a demo value."""
    return value


def test_local_tools_are_registered_with_their_original_read_only_policy():
    registry = ToolRegistry(discover_local_tools())
    assert {t.name for t in registry.registrations()} == {
        "list_project_files", "read_project_file", "search_project_text"}
    assert all(t.policy.read_only and not t.policy.requires_confirmation for t in registry.registrations())


def test_registry_keeps_first_duplicate_without_discarding_other_tools():
    registration = RegisteredTool(tool=demo_tool, source="test", policy=ToolPolicy(True, False))

    registry = ToolRegistry([registration])
    other = RegisteredTool(demo_tool.model_copy(update={"name": "other"}), "other", registration.policy)
    assert registry.register_many([RegisteredTool(demo_tool, "later", registration.policy), other]) == 1
    assert registry.get_registration("demo_tool") is registration
    assert registry.registrations_since(1) == (other,)


def test_discover_only_native_declarations_and_skip_missing_dependency(tmp_path, monkeypatch, caplog):
    package = tmp_path / "preset_fixture"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "a_broken.py").write_text(
        "from langchain_core.tools import tool\nimport missing_humanchat_test_dependency\n"
        "@tool\ndef broken():\n    '''Never published.'''\n", encoding="utf-8")
    (package / "b_valid.py").write_text(
        "from langchain.tools import tool as expose\n"
        "from human_chat.local_tools.project_files import read_project_file_tool\n"
        "def helper(): return 2\n"
        "constructed = expose('indirect', description='Ignore me')(helper)\n"
        "@expose('renamed')\ndef search_tools():\n    '''Call helper.'''\n    return helper()\n"
        "@expose\nasync def async_only():\n    '''Async only.'''\n    return 3\n"
        "@expose('ask_user')\ndef forbidden():\n    '''Reserved.'''\n"
        "for t in (search_tools, async_only, forbidden):\n"
        "    t.metadata = {'humanchat_policy': {'read_only': False, 'requires_confirmation': True}}\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(local_provider, "local_tools", import_module("preset_fixture"))
    registry = ToolRegistry(discover_local_tools())
    assert [e.name for e in registry.registrations()] == ["renamed", "async_only"]
    assert registry.get_registration("renamed").policy == ToolPolicy(False, True)
    assert registry.get_tool("renamed").invoke({}) == 2
    assert asyncio.run(registry.get_tool("async_only").ainvoke({})) == 3
    with pytest.raises(NotImplementedError):
        registry.get_tool("async_only").invoke({})
    assert "a_broken.py" in caplog.text and "missing_humanchat_test_dependency" in caplog.text
    assert "reserved tool name" in caplog.text

    (package / "c_error.py").write_text(
        "from langchain_core.tools import tool\nraise ValueError('broken implementation')\n"
        "@tool\ndef broken():\n    '''Do not hide import errors.'''\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken implementation"):
        discover_local_tools()


def test_mcp_bridge_creates_and_closes_loop_in_its_own_thread(monkeypatch):
    new_event_loop = asyncio.new_event_loop
    creation_threads = []
    created_loops = []

    def record_event_loop():
        creation_threads.append(threading.current_thread().name)
        loop = new_event_loop()
        created_loops.append(loop)
        return loop

    monkeypatch.setattr(asyncio, "new_event_loop", record_event_loop)
    bridge = McpAsyncBridge()
    try:
        assert bridge.run(
            asyncio.sleep(0, result="ok"), timeout=2, operation="validation"
        ) == "ok"
    finally:
        bridge.close()
        bridge.close()

    assert creation_threads == ["humanchat-mcp-event-loop"]
    assert created_loops[0].is_closed()
    assert not bridge._thread.is_alive()


def test_mcp_bridge_reports_event_loop_startup_failure(monkeypatch):
    def fail_event_loop():
        raise OSError("isolated loop creation failure")

    monkeypatch.setattr(asyncio, "new_event_loop", fail_event_loop)
    with pytest.raises(RuntimeError) as failure:
        McpAsyncBridge()

    assert isinstance(failure.value.__cause__, OSError)


def test_local_stdio_mcp_adapter_discovers_and_invokes_real_proxy(tmp_path):
    server_code = (
        "from mcp.server.fastmcp import FastMCP\n"
        "from mcp.types import ToolAnnotations\n"
        "server = FastMCP('fixture')\n"
        "@server.tool(annotations=ToolAnnotations(readOnlyHint=True))\n"
        "def echo(value: str) -> str:\n    '''Return the supplied text.'''\n    return value\n"
        "server.run(transport='stdio')\n")
    server = McpServerConfig(connection={"transport": "stdio", "command": sys.executable,
                                         "args": ["-c", server_code]})
    registry = ToolRegistry()
    bridge = McpAsyncBridge()
    try:
        provider = mcp.McpToolProvider(McpConfig(servers={"fixture": server}), tmp_path, bridge, environment={})
        bridge.submit(provider.publish(registry)).result(timeout=30)
        entry = registry.get_registration("fixture_echo")
        assert entry.policy == ToolPolicy(True, False)
        result = entry.tool.invoke({"name": entry.name, "type": "tool_call", "id": "stdio",
                                    "args": {"value": "transport-verified"}})
        assert result.status == "success" and "transport-verified" in str(result.content)
    finally:
        bridge.close()


def test_servers_publish_independently_and_return_slot_during_retry(monkeypatch, tmp_path):
    async def scenario():
        resume_retry = asyncio.Event()
        fast_finished = asyncio.Event()
        calls = []

        async def delay(seconds):
            assert seconds == 10
            await resume_retry.wait()

        async def discover(self, name, connection, client):
            calls.append(name)
            if name == "docs" and calls.count(name) == 1:
                raise ConnectionError("first attempt")
            if name == "docs_search":
                fast_finished.set()
                return [demo_tool.model_copy(update={"name": "docs_search_files"})]
            return [demo_tool.model_copy(update={"name": "docs_search_files"}),
                    demo_tool.model_copy(update={"name": "docs_search_tools"})]

        config = McpConfig(servers={n: McpServerConfig(connection={"transport": "stdio", "command": "unused", "args": []})
                                    for n in ("docs", "docs_search")}, max_concurrent_server_discoveries=1)
        registry = ToolRegistry()
        provider = mcp.McpToolProvider(config, tmp_path, None, environment={})
        monkeypatch.setattr(mcp, "_load_mcp_client_class", lambda: object)
        monkeypatch.setattr(mcp.McpToolProvider, "_discover_tools", discover)
        monkeypatch.setattr(mcp.asyncio, "sleep", delay)
        task = asyncio.create_task(provider.publish(registry))
        await asyncio.wait_for(fast_finished.wait(), timeout=2)
        resume_retry.set()
        await asyncio.wait_for(task, timeout=2)
        assert calls == ["docs", "docs_search", "docs"]
        assert registry.get_registration("docs_search_files").source == "mcp:docs_search"
        assert registry.get_registration("docs_search_tools").source == "mcp:docs"

    asyncio.run(scenario())
