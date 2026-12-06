import asyncio
import threading

import pytest
from langchain_core.tools import tool

import human_chat.mcp_provider as mcp
from human_chat.mcp_config import McpConfig, McpServerConfig
from human_chat.mcp_provider import McpAsyncBridge
from human_chat.tool_provider import (
    LocalProjectToolProvider,
    RegisteredTool,
    ToolRegistry,
)


@tool("demo_tool")
def demo_tool(value: str) -> str:
    """Return a demo value."""
    return value


def test_local_tools_are_registered_with_their_original_read_only_policy():
    registry = ToolRegistry(LocalProjectToolProvider().load_tools())
    assert {t.name for t in registry.registrations()} == {
        "list_project_files", "read_project_file", "search_project_text"}
    assert all(t.policy.read_only and not t.policy.requires_confirmation for t in registry.registrations())


def test_registry_keeps_first_duplicate_without_discarding_other_tools():
    registration = RegisteredTool(tool=demo_tool, source="test")

    registry = ToolRegistry([registration])
    other = RegisteredTool(demo_tool.model_copy(update={"name": "other"}), "other")
    assert registry.register_many([RegisteredTool(demo_tool, "later"), other]) == 1
    assert registry.get_registration("demo_tool") is registration
    assert registry.registrations_since(1) == registry.registrations_since(1) == (other,)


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
