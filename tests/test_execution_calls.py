"""Exercise the new call lifecycle in a real agent without launching business processes."""

import asyncio
import sqlite3

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained
from langgraph.graph import MessagesState, StateGraph
from langgraph.runtime import RunControl

from human_chat.agent.ask_user import ask_user
from human_chat.agent.tool_calls import ExecutorReview
from human_chat.config import Settings
from human_chat.context.execution_tools import prepare_execution_tools
from human_chat.conversation.interactions import TurnInteractions
from human_chat.conversation.models import ConversationTurn
from human_chat.local_tool_discovery import bind_builtin_tools
from human_chat.session_workspace import create_workspace
from human_chat.tool_permissions import PermissionRequest
from human_chat.tool_registry import RegisteredTool, ToolRegistry
from tests.model_fakes import FakeChatModel


@tool
def read(path: str, offset: int = 0) -> str:
    """Read a file."""
    raise AssertionError


@tool
def write(path: str, content: str) -> str:
    """Write a file."""
    raise AssertionError


@tool
def shell(command: str) -> str:
    """Run a command."""
    raise AssertionError


def _registry(executed):
    def execute(name, args, policy, directory):
        executed.append((name, args, policy, directory))
        return "done"

    files = read.model_copy(update={"metadata": {"humanchat_policy": {"requires_confirmation": False}}})
    command = shell.model_copy(update={"metadata": {"supports_permission_request": True}})
    edit = write.model_copy(update={"name": "edit"})
    return ToolRegistry(bind_builtin_tools(ask_user, [files, write, edit, command], execute))


def _call(key, name, **args):
    return {"id": key, "name": name, "args": args}


def _run(registry, work, calls, decide, *, saver=None, limit=20, static=False, next_calls=None):
    work.mkdir(exist_ok=True)
    batches = [calls] if next_calls is None else [calls, next_calls]
    model = FakeChatModel([*(AIMessage(content="", tool_calls=batch) for batch in batches), AIMessage(content="done")])
    initial = prepare_execution_tools(registry, work)
    agent = create_agent(
        model=model,
        tools=[entry.tool for entry in registry.registrations()] if static else [ask_user],
        middleware=[ExecutorReview(registry, Settings()),
                    ToolCallLimitMiddleware(thread_limit=limit, exit_behavior="continue")],
        checkpointer=saver,
    )
    context = {"work_dir": work, "initial_tools": initial, "request_approval": decide,
               "check_start": lambda *, approved: None}
    config = {"configurable": {"thread_id": "call-test"}}
    result = agent.invoke({"messages": [SystemMessage(content=initial.instructions), HumanMessage(content="test")]},
                          config, context=context)
    assert len(model.calls) == len(batches) + 1
    replies = [m for m in model.calls[-1] if isinstance(m, ToolMessage)]
    assert sorted(m.tool_call_id for m in replies) == sorted(c["id"] for batch in batches for c in batch)
    assert result["messages"][-1].content == "done"
    return {m.tool_call_id: m for m in replies}, model.calls[-1]


@pytest.mark.parametrize("static", [True, False])
def test_mixed_calls_and_quota_skip_only_completed_ids(tmp_path, static):
    executed, reviews = [], []
    registry = _registry(executed)
    work = tmp_path / "work"
    work.mkdir()
    (work / "a").touch()
    calls = [
        _call("a", "read", path="a", purpose="check"),
        _call("b", "write", path="b", content="not sent"),
        _call("c", "shell", command="run"),
        _call("d", "shell", command="over limit"),
    ]
    results, _ = _run(registry, work, calls, lambda req: reviews.append(req) or "reject", limit=3, static=static)
    assert [r.tool_call_id for r in reviews] == ["c"]
    assert [name for name, *_ in executed] == ["read"]
    assert executed[0][1]["path"] == str(work / "a") and "purpose" not in executed[0][1]
    assert results["a"].status == "success"
    assert results["b"].status == "error" and "purpose" in results["b"].content
    assert "拒绝" in results["c"].content
    assert results["d"].status == "error" and "limit" in results["d"].content.lower()


def test_same_tool_different_targets_and_checkpoint(tmp_path):
    executed, reviews = [], []
    registry = _registry(executed)
    work = tmp_path / "work"
    work.mkdir()
    (work / "existing").touch()

    def decide(request):
        reviews.append(request)
        return "approve" if request.tool_call_id == "a" else "reject"

    calls = [_call(key, "write", path=path, content="private-body", purpose="private-purpose")
             for key, path in [("a", "new"), ("b", "existing")]]
    with SqliteSaver.from_conn_string(str(tmp_path / "check.sqlite")) as saver:
        results, messages = _run(registry, work, calls, decide, saver=saver)
        snapshots = list(saver.list({"configurable": {"thread_id": "call-test"}}))
        assert snapshots and all("effective_policy" not in repr(s.checkpoint) for s in snapshots)
        assert all("tool_call_states" not in s.checkpoint["channel_values"] for s in snapshots)
    with sqlite3.connect(tmp_path / "check.sqlite") as db:
        for table, field in [("checkpoints", "checkpoint"), ("writes", "value")]:
            assert not db.execute(f"SELECT 1 FROM {table} WHERE instr({field}, ?)", (b"effective_policy",)).fetchone()
    assert len(reviews) == 2 and "private-" not in repr(reviews)
    assert "覆盖" in repr(reviews) and "新建" in repr(reviews)
    assert results["b"].status == "error" and results["a"].status == "success"
    [(_, args, policy, _)] = executed
    assert args == {"path": str(work / "new"), "content": "private-body", "write_operation": "create"}
    assert policy.rule_for(work / "new").access == "read_write"
    assert policy.rule_for(work / "existing").access == "read"
    original = next(m for m in messages if isinstance(m, AIMessage))
    assert original.tool_calls[0]["args"] == calls[0]["args"]


def test_file_modifications_never_request_a_directory_grant(tmp_path):
    executed, reviews = [], []
    work = tmp_path / "work"
    work.mkdir()
    (work / "actual").touch()
    calls = [_call(key, name, path=path, content="replacement", purpose="hidden")
             for key, name, path in [("1", "edit", "."), ("2", "edit", "absent"),
                                      ("3", "write", "."), ("4", "edit", "actual")]]
    results, _ = _run(_registry(executed), work, calls, lambda req: reviews.append(req) or "reject")
    assert [r.tool_call_id for r in reviews] == ["4"]
    assert "replacement" in repr(reviews) and "hidden" not in repr(reviews)
    assert all(r.status == "error" for r in results.values()) and not executed


def test_permission_schema_and_execution_copy(tmp_path):
    executed, reviews = [], []
    registry = _registry(executed)
    grant = {"network": {"reason": "download"}}
    calls = [_call("good", "shell", command="run", permission_request=grant),
             _call("none", "shell", command="runlocal")]
    for key, malformed in enumerate([{}, {"filesystem": []}, {"network": True}, {"network": {"reason": ""}},
                                     {"filesystem": [{"path": str(tmp_path), "access": "write"}]}]):
        calls.append(_call(str(key), "shell", command="invalid", permission_request=malformed))
    results, messages = _run(registry, tmp_path / "work", calls, lambda req: reviews.append(req) or "approve")
    assert {r.tool_call_id for r in reviews} == {"good", "none"} and len(reviews) == 2
    assert "download" in repr(reviews) and "任意公网" in repr(reviews)
    assert len(executed) == 2
    for _, args, policy, _ in executed:
        assert set(args) == {"command"}
        assert policy.public_egress == (args["command"] == "run")
    assert next(m for m in messages if isinstance(m, AIMessage)).tool_calls[0]["args"]["permission_request"] == grant
    assert all("permission_request" in results[str(i)].content for i in range(5))


@pytest.mark.parametrize("mode", ["mcp_stdio", "mcp_remote"])
def test_third_party_owns_both_same_named_fields(tmp_path, mode):
    reviews, executed = [], []

    @tool
    def docs_lookup(purpose: str, permission_request: dict) -> str:
        """External lookup."""
        executed.append((purpose, permission_request))
        return "ok"

    registry = ToolRegistry([RegisteredTool(docs_lookup, "mcp:docs", execution_mode=mode, original_name="lookup")])
    calls = [_call("a", "docs_lookup", purpose="business", permission_request={"id": 3}),
             _call("b", "docs_lookup", purpose="missing")]
    results, _ = _run(registry, tmp_path / "work", calls, lambda req: reviews.append(req) or "approve")
    assert [req.tool_call_id for req in reviews] == ["a"]
    assert executed == [("business", {"id": 3})]
    assert "permission_request" in results["b"].content and results["b"].status == "error"


def test_reused_id_cannot_borrow_a_previous_grant_or_static_tool(tmp_path):
    executed, reviews = [], []
    registry = _registry(executed)
    first = [_call("same", "write", path="first", purpose="first", content="one")]
    later = [_call("same", "write", path="next", purpose="second", content="two"),
             _call("missing", "read", purpose="missing path"),
             _call("unknown", "not_available")]

    def decide(request):
        reviews.append(request)
        return "approve" if len(reviews) == 1 else "reject"

    results, _ = _run(registry, tmp_path / "work", first, decide, static=True, next_calls=later)
    assert len(reviews) == 2
    assert "first" in repr(reviews[0]) and "next" in repr(reviews[1])
    assert len(executed) == 1 and executed[0][1]["content"] == "one"
    assert "拒绝" in results["same"].content
    assert "path" in results["missing"].content and "不可用" in results["unknown"].content


@pytest.mark.parametrize("outcome", ["approve", "reject", "timeout", "directory", "stop", "stop_after_approval"])
def test_waits_are_per_tool_and_never_checkpointed(tmp_path, monkeypatch, outcome):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    work = create_workspace("one")
    (work / "a").touch()
    executed = []
    registry = _registry(executed)
    initial = prepare_execution_tools(registry, work)
    calls = [
        _call("b", "write", path="new", content="hello", purpose="save"),
        _call("c", "ask_user", question="存到哪里？"),
        _call("a", "read", path="a", purpose="read"),
    ]
    model = FakeChatModel([AIMessage(content="", tool_calls=calls), AIMessage(content="done")])
    child = create_agent(model, tools=[ask_user], middleware=[ExecutorReview(registry, Settings())])

    def execute(state, config: RunnableConfig):
        return child.invoke({"messages": state["messages"]}, config=config)

    workflow = StateGraph(MessagesState)
    workflow.add_node("execute", execute)
    workflow.set_entry_point("execute")
    database = tmp_path / "state.sqlite"

    async def scenario(graph):
        events = asyncio.Queue()
        turn = ConversationTurn("turn", "one", control=RunControl())
        callbacks = turn.interactions = TurnInteractions(turn, events)
        if outcome == "stop_after_approval":
            original = PermissionRequest.recheck_targets

            def stop_during_check(self, **options):
                original(self, **options)
                turn.control.request_drain("cancel")

            monkeypatch.setattr(PermissionRequest, "recheck_targets", stop_during_check)
        context = {"work_dir": work, "initial_tools": initial, "check_start": callbacks.check_start,
                   "request_approval": callbacks.request_approval, "request_user_input": callbacks.request_user_input}
        messages = [SystemMessage(content=initial.instructions), HumanMessage(content="run")]
        task = asyncio.create_task(asyncio.to_thread(
            graph.invoke, {"messages": messages}, {"configurable": {"thread_id": "one"}},
            context=context, control=turn.control,
        ))

        async def wait_for_start(name):
            while name not in [entry[0] for entry in executed]:
                await asyncio.sleep(0.01)

        try:
            first = await asyncio.wait_for(events.get(), 4)
            second = await asyncio.wait_for(events.get(), 4)
            assert len(first.data["items"]) == 1 and len(second.data["items"]) == 2
            items = {i["kind"]: i["item_id"] for i in second.data["items"]}
            await asyncio.wait_for(wait_for_start("read"), 2)
            assert [e[0] for e in executed] == ["read"] and len(model.calls) == 1
            assert executed[0][2].rule_for(work / "new").access == "read"
            if outcome == "stop":
                turn.request_stop("cancel")
            elif outcome == "timeout":
                loop = asyncio.get_running_loop()
                now = loop.time()
                with monkeypatch.context() as patch:
                    patch.setattr(loop, "time", lambda: now + 301)
                    for item_id in items.values():
                        callbacks._settle(item_id)
            else:
                if outcome == "directory":
                    work.rename(tmp_path / "moved")
                callbacks.submit(items["tool"], {"decision": "reject" if outcome == "reject" else "approve"})
                if outcome == "stop_after_approval":
                    callbacks.submit(items["user_input"], {"decision": "decline"})
                if outcome == "approve":
                    await asyncio.wait_for(wait_for_start("write"), 2)
                    assert executed[1][2].rule_for(work / "new").access == "read_write"
                    assert len(model.calls) == 1 and not task.done()
                    callbacks.submit(items["user_input"], {"decision": "respond", "message": "  原文  "})
                if outcome == "reject":
                    callbacks.submit(items["user_input"], {"decision": "decline"})
            if outcome in ("stop", "directory", "stop_after_approval"):
                with pytest.raises(GraphDrained):
                    await asyncio.wait_for(task, 4)
                assert (turn.workspace_error is not None) == (outcome == "directory")
                assert len(model.calls) == 1
            else:
                await asyncio.wait_for(task, 4)
                assert len(model.calls) == 2
                replies = [m for m in model.calls[1] if isinstance(m, ToolMessage)]
                assert sorted(m.tool_call_id for m in replies) == ["a", "b", "c"]
                by_id = {m.tool_call_id: m for m in replies}
                answer = by_id["c"]
                assert answer.name == "ask_user"
                if outcome == "approve":
                    assert answer.content == "  原文  "
                    assert answer.artifact == {"question": "存到哪里？", "answer": answer.content}
                    assert by_id["b"].status == "success"
                else:
                    reason = "拒绝" if outcome == "reject" else "超时"
                    assert reason in by_id["b"].content and by_id["b"].status == "error"
                    assert reason in answer.content and answer.artifact is None
            assert [e[0] for e in executed] == (["read", "write"] if outcome == "approve" else ["read"])
        finally:
            turn.close_interactions()

    with SqliteSaver.from_conn_string(str(database)) as saver:
        asyncio.run(scenario(workflow.compile(checkpointer=saver)))
    with sqlite3.connect(database) as db:
        for table, field in [("checkpoints", "checkpoint"), ("writes", "value")]:
            for marker in (b"TurnInteractions", b"request_user_input", b"effective_policy", b"Future"):
                assert not db.execute(f"SELECT 1 FROM {table} WHERE instr({field}, ?)", (marker,)).fetchone()


def test_approved_file_cannot_become_directory_grant(tmp_path):
    executed = []
    work = tmp_path / "work"

    def decide(request):
        (work / "new").mkdir()
        return "approve"

    replies, _ = _run(_registry(executed), work, [
        _call("b", "write", path="new", content="hello", purpose="save")
    ], decide)
    assert not executed and "目标类型改变" in replies["b"].content


def test_shell_cannot_repurpose_a_removed_file_as_a_new_tree(tmp_path):
    executed = []
    target = tmp_path / "existing"
    target.touch()
    grants = [{"path": str(target), "access": "read_write", "reason": "update file"}]

    def approve(request):
        target.rename(tmp_path / "moved")
        return "approve"

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    replies, _ = _run(_registry(executed), sessions / "work", [
        _call("a", "shell", command="test", permission_request={"filesystem": grants})
    ], approve)
    assert not executed and "目标类型改变" in replies["a"].content
