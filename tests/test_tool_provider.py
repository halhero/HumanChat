import asyncio
import json
import sys
import threading
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.tools import tool

import human_chat.mcp_provider as mcp
import human_chat.local_tool_discovery as local_provider
from human_chat.local_tool_discovery import bind_builtin_tools, discover_local_tools
from human_chat.config import Settings
from human_chat.mcp_config import McpConfig, McpConfigError, McpServerConfig, load_mcp_config
from human_chat.mcp_provider import McpAsyncBridge
from human_chat.tool_registry import (
    ToolPolicy,
    RegisteredTool,
    ToolRegistry,
)
from human_chat.tool_search import ToolSearch


@tool("demo_tool")
def demo_tool(value: str) -> str:
    """Return a demo value."""
    return value


def test_bundled_project_tools_still_waive_confirmation():
    registry = ToolRegistry(discover_local_tools())
    assert {t.name for t in registry.registrations()} == {
        "list_project_files", "read_project_file", "search_project_text"}
    assert all(not t.policy.requires_confirmation for t in registry.registrations())


def test_local_policy_omissions_and_invalid_declarations(tmp_path, monkeypatch, caplog):
    metadata = {
        "absent": None, "unrelated": {"label": "example"}, "empty": {"humanchat_policy": {}},
        "protected": {"humanchat_policy": {"requires_confirmation": True}},
        "removed": {"humanchat_policy": {"read_only": True}},
        "typo": {"humanchat_policy": {"requires_confirmation": False, "typpo": True}},
        "bad_bool": {"humanchat_policy": {"requires_confirmation": "false"}},
        "bad_map": {"humanchat_policy": None},
    }
    package = tmp_path / "policy_fixture"
    package.mkdir()
    (package / "__init__.py").touch()
    text = "from langchain.tools import tool\ncalls = []\n"
    for name, fields in metadata.items():
        text += f"@tool\ndef {name}():\n    '''Test policy.'''\n    calls.append('{name}')\n"
        if fields is not None:
            text += f"{name}.metadata = {fields!r}\n"
    (package / "presets.py").write_text(text, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(local_provider, "local_tools", import_module("policy_fixture"))
    registry = ToolRegistry(discover_local_tools())
    assert {t.name: t.policy for t in registry.registrations()} == {
        "absent": ToolPolicy(), "unrelated": ToolPolicy(),
        "empty": ToolPolicy(), "protected": ToolPolicy()}
    assert RegisteredTool(demo_tool, "test").policy.requires_confirmation
    for name, reason in [("typo", "unknown humanchat_policy field 'typpo'"),
                         ("removed", "unknown humanchat_policy field 'read_only'"),
                         ("bad_bool", "requires_confirmation must be a boolean"),
                         ("bad_map", "humanchat_policy must be a mapping")]:
        assert any(name in message and reason in message for message in caplog.messages)

    from langchain_core.messages import AIMessage, ToolMessage
    from langgraph.runtime import RunControl
    import human_chat.application as application
    import human_chat.agent.graph as graph
    from tests.model_fakes import FakeChatModel, discover, stub_embeddings
    from tests.application_settings import isolated_settings

    model = FakeChatModel([discover("protected"), AIMessage(content="", tool_calls=[
        {"id": "read", "name": "protected", "args": {}}]), AIMessage(content="stopped")])
    stub_embeddings(monkeypatch)
    monkeypatch.setattr(graph, "create_chat_model", lambda settings: model)
    # Use just this registered entry so retrieval's top-three cap is irrelevant.
    from contextlib import nullcontext
    monkeypatch.setattr(application, "open_tool_registry",
                        lambda settings: nullcontext(ToolRegistry([registry.get_registration("protected")])))
    with application.open_human_chat_application(isolated_settings(tmp_path)) as app:
        session = app.create_session()
        list(app.stream_turn(session.id, "protected", control=RunControl()))
        assert app.recover_session_review(session)["action_requests"][0]["name"] == "protected"
        list(app.resume_turn(session.id, {"decisions": [{"type": "reject", "message": "rejected"}]},
                             control=RunControl()))
        assert any(isinstance(msg, ToolMessage) and msg.tool_call_id == "read" and "rejected" in msg.content
                   for request in model.calls for msg in request)
        assert import_module("policy_fixture.presets").calls == []


def test_internal_names_do_not_reach_registry_or_search(caplog):
    registry = ToolRegistry()
    names = ["ask_user", "search_tools", "StepResultSubmission", "docs_search_tools"]
    assert registry.register_many([RegisteredTool(demo_tool.model_copy(update={"name": n}), "test")
                                   for n in names]) == 1
    search = ToolSearch(registry, SimpleNamespace(embed_documents=lambda texts: [[1]] * len(texts)))
    assert [t.name for t in registry.registrations()] == ["docs_search_tools"]
    assert [c["name"] for c in search.search(["match"])[0].candidates] == ["docs_search_tools"]
    for name, purpose in zip(names, ["user input", "tool catalog", "plan step result"]):
        assert any(name in message and purpose in message for message in caplog.messages)


def test_bound_builtins_wait_for_call_specific_policy_and_directory(tmp_path):
    from langchain_core.messages import AIMessage
    from langgraph.graph import START, StateGraph
    from langgraph.prebuilt import ToolNode

    @tool
    def file_action(path: str, value: str = "") -> str:
        """A declaration, never a host-side execution path."""
        raise AssertionError("host action was invoked")

    calls = []
    def execute(name, arguments, policy, directory):
        calls.append((name, arguments, policy, directory))
        return "done"

    ask = demo_tool.model_copy(update={"name": "ask_user"})
    declarations = [file_action.model_copy(update={"name": name}) for name in ("read", "write", "edit", "shell")]
    registry = ToolRegistry(bind_builtin_tools(ask, declarations, execute))
    assert len(registry.registrations()) == 5 and not calls
    assert registry.get_tool("ask_user") is ask
    assert not registry.get_registration("ask_user").policy.requires_confirmation
    for entry in registry.registrations()[1:]:
        assert entry.execution_mode == "sandbox"
        assert entry.tool.args == file_action.args
    graph = StateGraph(dict)
    graph.add_node("tools", ToolNode([registry.get_tool("write")]))
    graph.add_edge(START, "tools")
    compiled = graph.compile()
    for i in range(3):
        call_id = str(i)
        directory = tmp_path / call_id
        record = {"resolved_path": str(directory / "actual"), "write_operation": "create"}
        if i:
            record["effective_policy"] = {"only": call_id}
        message = AIMessage(content="", tool_calls=[{
            "id": call_id, "name": "write", "args": {"path": "requested", "value": "ok"}}])
        result = compiled.invoke({"messages": [message], "tool_call_states": {call_id: record}},
                                 context={"work_dir": directory})
        reply, = result["messages"]
        assert reply.tool_call_id == call_id and reply.status == ("success" if i else "error")
        assert len(calls) == i
        if i:
            assert calls[-1] == ("write", {"path": str(directory / "actual"), "value": "ok",
                                          "write_operation": "create"}, {"only": call_id}, directory)


@pytest.mark.parametrize(("connection", "mode"), [
    ({"transport": "http", "url": "http://localhost/unused"}, "mcp_remote"),
    ({"transport": "stdio", "command": "unused", "args": []}, "mcp_stdio"),
])
def test_mcp_names_and_root_conflicts_are_resolved_before_publication(tmp_path, caplog, connection, mode):
    from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
    from mcp.types import CallToolResult, Tool

    sent = []
    async def call(name, args, **kwargs):
        sent.append((name, args))
        return CallToolResult(content=[])

    def declaration(name, properties, required=()):
        return convert_mcp_tool_to_langchain_tool(
            SimpleNamespace(call_tool=call), Tool(name=name, description="example", inputSchema={
                "type": "object", "properties": properties, "required": list(required)}))

    string = {"type": "string"}
    conflict_keys = ["runtime", "config", "run_manager"]
    conflicts = {f"{kind}_{key}": [key] for key in conflict_keys for kind in ("optional", "required")}
    conflicts["multiple"] = ["config", "runtime"]
    tools = [declaration(name, dict.fromkeys(keys, string), keys if name.startswith("required") else [])
             for name, keys in conflicts.items()]
    names = ["repo.list", "repo_list", "a" * 80 + "1", "a" * 80 + "2", "skip.this"]
    nested = {"data": {"type": "object", "properties": {"runtime": string}}}
    tools.extend(declaration(name, nested) for name in names)
    server = McpServerConfig(connection=connection, exclude_tools=["skip.this"])
    bridge = McpAsyncBridge()
    try:
        provider = mcp.McpToolProvider(Settings(mcp_config_path=tmp_path / "mcp.json"), bridge, concurrency=1, environment={})
        entries = provider._build_registrations("github", server, tools)
        mapping = {e.original_name: e.name for e in entries}
        assert set(mapping) == set(names[:-1])
        assert len(set(mapping.values())) == 4 and all(len(n) <= 64 for n in mapping.values())
        assert mapping["repo_list"] == "github_repo_list"
        assert mapping["repo.list"].startswith("github_repo_list__")
        assert mapping == {e.original_name: e.name for e in
                           provider._build_registrations("github", server, tools[::-1])}
        for name, keys in conflicts.items():
            assert f"github:{name}: top-level parameters {', '.join(keys)} conflict" in caplog.text
        alias = mapping["repo.list"]
        first = RegisteredTool(demo_tool.model_copy(update={"name": alias}), "local_project")
        registry = ToolRegistry([first, *entries])
        assert registry.get_registration(alias) is first
        assert any(all(s in line for s in (alias, "repo.list", "mcp:github", "local_project"))
                   for line in caplog.messages)
        assert not sent
        for entry in entries:
            assert entry.execution_mode == mode
            entry.tool.invoke({"data": {"runtime": "business"}})
        assert sent == [(n, {"data": {"runtime": "business"}}) for n in names[:-1]]
    finally:
        bridge.close()


def test_duplicate_remote_address_drops_whole_group(tmp_path, caplog):
    server = McpServerConfig(connection={"transport": "stdio", "command": "unused", "args": []})
    provider = mcp.McpToolProvider(Settings(mcp_config_path=tmp_path / "mcp.json"), None, concurrency=1, environment={})
    tools = [demo_tool.model_copy(update={"name": n}) for n in ("files", "files", "list")]
    registry = ToolRegistry(provider._build_registrations("archive", server, tools))
    assert [t.name for t in registry.registrations()] == ["archive_list"]
    assert registry.get_tool("archive_list").invoke({"value": "ok"}) == "ok"
    assert any(all(part in m for part in ("archive", "'files'", "archive_files", "2 times", "skipping all"))
               for m in caplog.messages)


def test_registry_keeps_first_duplicate_without_discarding_other_tools():
    registration = RegisteredTool(tool=demo_tool, source="test", policy=ToolPolicy(requires_confirmation=False))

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
        "    t.metadata = {'humanchat_policy': {'requires_confirmation': True}}\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(local_provider, "local_tools", import_module("preset_fixture"))
    registry = ToolRegistry(discover_local_tools())
    assert [e.name for e in registry.registrations()] == ["renamed", "async_only"]
    assert registry.get_registration("renamed").policy == ToolPolicy()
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


def test_registry_exit_waits_for_discovery_cleanup_and_cancels_retry_and_queue(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from human_chat import tool_resources

    active, retrying, cleaning, release, cleaned = (threading.Event() for _ in range(5))
    attempts = []
    async def discover(self, name, connection, client):
        attempts.append(name)
        if name == "retry":
            raise ConnectionError("offline")
        assert name == "active"
        active.set()
        try:
            await asyncio.Future()
        finally:
            cleaning.set()
            await asyncio.to_thread(release.wait)
            cleaned.set()

    async def retry_delay(seconds):
        assert seconds == 10
        retrying.set()
        await asyncio.Future()

    server = McpServerConfig(connection={"transport": "stdio", "command": "unused", "args": []})
    config = McpConfig(servers=dict.fromkeys(("retry", "active", "queued"), server),
                       max_concurrent_server_discoveries=1)
    monkeypatch.setattr(tool_resources, "load_mcp_config", lambda path: config)
    monkeypatch.setattr(mcp, "_load_mcp_client_class", lambda: object)
    monkeypatch.setattr(mcp.McpToolProvider, "_discover_tools", discover)
    monkeypatch.setattr(mcp.asyncio, "sleep", retry_delay)
    resources = tool_resources.open_tool_registry(Settings(mcp_enabled=True, mcp_config_path=tmp_path / "unused"))
    registry = resources.__enter__()
    initial = registry.registrations()
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            assert active.wait(3) and retrying.wait(3)
        finally:
            closing = executor.submit(resources.__exit__, None, None, None)
            try:
                assert cleaning.wait(3)
                # Specifically distinguish joining the task from the old five-second thread timeout.
                with pytest.raises(TimeoutError):
                    closing.result(timeout=5.2)
            finally:
                release.set()
        closing.result(timeout=3)
    assert cleaned.is_set() and attempts == ["retry", "active"]
    assert registry.registrations() == initial


@pytest.mark.parametrize("scope", ["default_policy", "tool_policies"])
def test_removed_policy_is_invalid_even_on_disabled_service(tmp_path, scope):
    from human_chat.tool_resources import open_tool_registry

    example = Path(__file__).parents[1] / "config" / "mcp_servers.example.json"
    config = load_mcp_config(example).model_dump(mode="json")
    server = config["servers"]["langchain_docs"]
    assert not server["enabled"]
    old = {"read_only": False}
    server[scope] = old if scope == "default_policy" else {"search": old}
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(McpConfigError, match="read_only"):
        with open_tool_registry(Settings(mcp_enabled=True, mcp_config_path=path)):
            pytest.fail("MCP startup accepted a removed policy field")


def test_local_stdio_mcp_adapter_discovers_and_invokes_real_proxy(tmp_path, monkeypatch):
    monkeypatch.setattr("human_chat.tool_permissions._known_folder", lambda _: None)
    server_code = (
        "from mcp.server.fastmcp import FastMCP\n"
        "from mcp.types import ToolAnnotations\n"
        "server = FastMCP('fixture')\n"
        "@server.tool(name='echo.text', annotations=ToolAnnotations(readOnlyHint=True))\n"
        "def echo(value: str) -> str:\n    '''Return the supplied text.'''\n    return value\n"
        "server.run(transport='stdio')\n")
    server = McpServerConfig(connection={"transport": "stdio", "command": sys.executable,
                                         "args": ["-c", server_code]},
                             default_policy={"requires_confirmation": False})
    registry = ToolRegistry()
    bridge = McpAsyncBridge()
    try:
        provider = mcp.McpToolProvider(Settings(mcp_config_path=tmp_path / "mcp.json"), bridge, concurrency=1, environment={})
        bridge.submit(provider.publish(registry, {"fixture": server})).result(timeout=30)
        entry, = registry.registrations()
        assert entry.original_name == "echo.text" and entry.execution_mode == "mcp_stdio"
        assert entry.name.startswith("fixture_echo_text__")
        assert entry.policy.requires_confirmation
        result = entry.tool.invoke({"name": entry.name, "type": "tool_call", "id": "stdio",
                                    "args": {"value": "transport-verified"}})
        assert result.status == "success" and "transport-verified" in str(result.content)
        assert result.name == entry.name and result.tool_call_id == "stdio"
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
                return [demo_tool.model_copy(update={"name": "files"})]
            return [demo_tool.model_copy(update={"name": "search_files"}),
                    demo_tool.model_copy(update={"name": "search_tools"})]

        config = McpConfig(servers={n: McpServerConfig(connection={"transport": "stdio", "command": "unused", "args": []})
                                    for n in ("docs", "docs_search")}, max_concurrent_server_discoveries=1)
        registry = ToolRegistry()
        provider = mcp.McpToolProvider(Settings(mcp_config_path=tmp_path / "mcp.json"), None, concurrency=config.max_concurrent_server_discoveries, environment={})
        monkeypatch.setattr(mcp, "_load_mcp_client_class", lambda: object)
        monkeypatch.setattr(mcp.McpToolProvider, "_discover_tools", discover)
        monkeypatch.setattr(mcp.asyncio, "sleep", delay)
        task = asyncio.create_task(provider.publish(registry, config.servers))
        await asyncio.wait_for(fast_finished.wait(), timeout=2)
        resume_retry.set()
        await asyncio.wait_for(task, timeout=2)
        assert calls == ["docs", "docs_search", "docs"]
        fast, files, other = registry.registrations()
        assert (fast.source, fast.original_name) == ("mcp:docs_search", "files")
        assert fast.name.startswith("docs_search_files__")
        assert (files.name, files.original_name, files.source) == ("docs_search_files", "search_files", "mcp:docs")
        assert registry.get_registration("docs_search_tools").source == "mcp:docs"

    asyncio.run(scenario())
