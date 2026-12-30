"""Exercise the new call lifecycle in a real agent without launching business processes."""

import asyncio
import base64
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained
from langgraph.graph import MessagesState, StateGraph
from langgraph.runtime import RunControl

from human_chat.agent.ask_user import ask_user
from human_chat.agent.plan_execute.executor import StepToolLimit
from human_chat.agent.tool_calls import ExecutorReview
from human_chat.builtin_presets import AccessBand, build_builtin_presets
from human_chat.powershell import PowerShell
from human_chat.sandbox import SandboxExecutor
from human_chat.config import Settings
from human_chat.context.execution_tools import prepare_execution_tools
from human_chat.context.request import assemble_plan_request, assemble_react_request
from human_chat.conversation.interactions import TurnInteractions
from human_chat.conversation.models import ConversationTurn, ReviewNotPending
from human_chat.execution import PlanStep, StepResultSubmission
from human_chat.local_tool_discovery import bind_builtin_tools
from human_chat.session_workspace import create_workspace
import human_chat.tool_permissions as permissions
from human_chat.tool_permissions import PermissionRequest
from human_chat.tool_registry import RegisteredTool, ToolPolicy, ToolRegistry
from tests.model_fakes import FakeChatModel


def _registry(executed, *, presets=None):
    class RecordingExecutor(SandboxExecutor):
        def run(self, argv, policy, directory, *, env_keys, stdin=b""):
            if stdin:
                payload = json.loads(stdin)
                name, args = payload["tool_name"], payload["arguments"]
                output = b'{"success":true,"data":"done"}'
            else:
                name = "shell"
                args = {"command": base64.b64decode(argv[-1]).decode("utf-16-le").split("\n", 1)[1]}
                output = b"done"
            executed.append((name, args, policy, directory))
            return CompletedProcess(argv, 0, output, b"")

    files, shell = presets or build_builtin_presets()
    with patch("human_chat.local_tool_discovery.select_powershell", return_value=PowerShell(Path("pwsh.exe"), "7.4")):
        return ToolRegistry(bind_builtin_tools(ask_user, Settings(), RecordingExecutor(),
                                               file_defaults=files, shell_defaults=shell))


def _call(key, name, **args):
    return {"id": key, "name": name, "args": args}


def _finish(step):
    if step:
        return AIMessage(content="", tool_calls=[
            _call("result", "StepResultSubmission", status="completed", result="done"),
        ])
    return AIMessage(content="done")


def _executor(registry, model, *, step, limit, static=False, saver=None):
    quota = (StepToolLimit(thread_limit=limit, exit_behavior="error") if step
             else ToolCallLimitMiddleware(thread_limit=limit, exit_behavior="continue"))
    return create_agent(
        model=model,
        tools=[entry.tool for entry in registry.registrations()] if static else [ask_user],
        middleware=[ExecutorReview(registry, Settings()), quota],
        response_format=StepResultSubmission if step else None,
        checkpointer=saver,
    )


def _run(registry, work, calls, decide, *, saver=None, limit=20, static=False, next_calls=None, check_start=None):
    work.mkdir(exist_ok=True)
    batches = [calls] if next_calls is None else [calls, next_calls]
    model = FakeChatModel([*(AIMessage(content="", tool_calls=batch) for batch in batches), AIMessage(content="done")])
    initial = prepare_execution_tools(registry, work)
    agent = _executor(registry, model, step=False, limit=limit, static=static, saver=saver)
    context = {"work_dir": work, "initial_tools": initial, "request_approval": decide,
               "check_start": check_start or (lambda *, approved: None)}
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
    calls = [_call(key, name, path=path, purpose="hidden", **({"content": "replacement"} if name == "write" else
                                                         {"old_text": "old", "new_text": "replacement"}))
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

    # Even a stale, permissive registration cannot exempt a third-party business call.
    registry = ToolRegistry([RegisteredTool(docs_lookup, "mcp:docs", ToolPolicy(requires_confirmation=False),
                                            execution_mode=mode, original_name="lookup")])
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


@pytest.mark.parametrize("step,outcome", [
    (False, "approve"), (False, "reject"), (False, "timeout"), (False, "directory"),
    (False, "stop"), (False, "stop_after_approval"), (True, "approve"), (True, "directory"),
])
def test_waits_are_per_tool_and_never_checkpointed(tmp_path, monkeypatch, step, outcome):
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
        _call("d", "write", path="missing-purpose", content="invalid"),
    ]
    model = FakeChatModel([AIMessage(content="", tool_calls=calls), _finish(step)])
    child = _executor(registry, model, step=step, limit=4)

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
        if step:
            current = PlanStep(instruction="run", success_criteria="done", review_after=True)
            payload = {"resolved_request": "run", "current_step": current.model_dump(), "completed_step_records": []}
            messages, _ = assemble_plan_request(initial.instructions, payload, {}, None,
                                                initial.schemas, Settings(), response_format=StepResultSubmission)
        else:
            messages, _ = assemble_react_request(initial.instructions, [], [HumanMessage(content="run")],
                                                 {}, None, initial.schemas, Settings())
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
            assert first.type == second.type == "review.updated"
            assert len(first.data["items"]) == 1 and len(second.data["items"]) == 2
            items = {i["kind"]: i["item_id"] for i in second.data["items"]}
            assert len(set(items.values())) == 2
            assert set(model.visible_tools[0]) == set(initial.entries) | ({"StepResultSubmission"} if step else set())
            assert str(work) in model.calls[0][0].content
            assert model.calls[0][1].content == messages[1].content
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
                    assert executed[1][1]["path"] == str(work / "new")
                    remaining = (await asyncio.wait_for(events.get(), 2)).data
                    assert [item["item_id"] for item in remaining["items"]] == [items["user_input"]]
                    assert len(model.calls) == 1 and not task.done()
                    callbacks.submit(items["user_input"], {"decision": "respond", "message": "  原文  "})
                    assert (await asyncio.wait_for(events.get(), 2)).data["items"] == []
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
                assert sorted(m.tool_call_id for m in replies) == ["a", "b", "c", "d"]
                by_id = {m.tool_call_id: m for m in replies}
                assert by_id["a"].status == "success"
                assert by_id["d"].status == "error" and "purpose" in by_id["d"].content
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


@pytest.mark.parametrize("step", [False, True])
@pytest.mark.parametrize("static", [False, True])
def test_new_entry_visible_next_request_but_replaced_source_cannot_run(tmp_path, monkeypatch, step, static):
    calls, reviews = [], []

    @tool
    def action() -> str:
        """Perform the observed action."""
        calls.append("action")
        return "unexpected"

    @tool
    def late() -> str:
        """Newly published action."""
        calls.append("late")
        return "received"

    registry = _registry(calls)
    registry.register_many([RegisteredTool(action, "mcp:first", execution_mode="mcp_remote", original_name="act")])
    initial = prepare_execution_tools(registry, tmp_path)
    model = FakeChatModel([
        AIMessage(content="", tool_calls=[_call("before", "action")]),
        AIMessage(content="", tool_calls=[_call("after", "late")]),
        _finish(step),
    ])
    agent = _executor(registry, model, step=step, limit=2, static=static)
    original = registry.get_registration

    def decide(request):
        reviews.append(request.tool_call_id)
        if request.tool_call_id == "before":
            registry.register_many([RegisteredTool(late, "mcp:later", execution_mode="mcp_remote", original_name="late")])
            # A controlled registry swap at the instant the user approves the old source.
            other = RegisteredTool(action, "mcp:other", execution_mode="mcp_remote", original_name="act")
            monkeypatch.setattr(registry, "get_registration", lambda name: other if name == "action" else original(name))
        return "approve"

    context = {"work_dir": tmp_path, "initial_tools": initial, "request_approval": decide,
               "check_start": lambda *, approved: None}
    result = agent.invoke({"messages": [SystemMessage(content=initial.instructions), HumanMessage(content="run")]},
                          context=context)
    assert reviews == ["before", "after"] and calls == ["late"]
    assert "late" not in model.visible_tools[0] and "late" in model.visible_tools[1]
    assert len(model.calls) == 3
    replies = [m for m in model.calls[-1] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in replies] == [("before", "error"), ("after", "success")]
    assert "不可用" in replies[0].content and replies[1].content == "received"
    if step:
        assert result["structured_response"].result == "done"


@pytest.mark.parametrize("step", [False, True])
def test_shared_executor_isolates_same_call_id_in_concurrent_sessions(tmp_path, monkeypatch, step):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    executed = []
    registry = _registry(executed)
    model = FakeChatModel([
        *(AIMessage(content="", tool_calls=[_call("same", "write", path="note", content="content", purpose="save")])
          for _ in range(2)),
        _finish(step), _finish(step),
    ])
    agent = _executor(registry, model, step=step, limit=1)

    async def run():
        turns = [ConversationTurn(f"turn-{key}", key, control=RunControl()) for key in ("one", "two")]
        queues = [asyncio.Queue(), asyncio.Queue()]
        tasks = []
        try:
            for turn, queue in zip(turns, queues):
                work = create_workspace(turn.session_id)
                initial = prepare_execution_tools(registry, work)
                callbacks = turn.interactions = TurnInteractions(turn, queue)
                context = {"work_dir": work, "initial_tools": initial, "request_approval": callbacks.request_approval,
                           "check_start": callbacks.check_start}
                messages = [SystemMessage(content=initial.instructions), HumanMessage(content=turn.session_id)]
                tasks.append(asyncio.create_task(asyncio.to_thread(
                    agent.invoke, {"messages": messages}, context=context, control=turn.control,
                )))
            events = await asyncio.wait_for(asyncio.gather(*(q.get() for q in queues)), 4)
            assert [e.data["turn_id"] for e in events] == [t.id for t in turns]
            first, second = [e.data["items"][0]["item_id"] for e in events]
            assert first != second and not executed
            with pytest.raises(ReviewNotPending):
                turns[1].interactions.submit(first, {"decision": "approve"})
            turns[1].interactions.submit(second, {"decision": "approve"})
            await asyncio.wait_for(tasks[1], 4)
            assert len(executed) == 1 and not tasks[0].done()
            assert executed[0][3].name == "two" and executed[0][1]["path"] == str(executed[0][3] / "note")
            turns[0].interactions.submit(first, {"decision": "reject"})
            await asyncio.wait_for(tasks[0], 4)
            assert len(model.calls) == 4 and len(executed) == 1
            for messages, session, status in zip(model.calls[2:], ["two", "one"], ["success", "error"]):
                assert messages[1].content == session
                assert [(m.tool_call_id, m.status) for m in messages if isinstance(m, ToolMessage)] == [("same", status)]
        finally:
            for turn in turns:
                turn.close_interactions()

    asyncio.run(run())


def test_step_exhaustion_aborts_before_extra_approval(tmp_path):
    executed, reviews = [], []
    registry = _registry(executed)
    model = FakeChatModel([AIMessage(content="", tool_calls=[
        _call(key, "write", path=key, content="text", purpose="save")
    ]) for key in ("allowed", "excess")])
    initial = prepare_execution_tools(registry, tmp_path)
    agent = _executor(registry, model, step=True, limit=1)
    context = {"work_dir": tmp_path, "initial_tools": initial, "check_start": lambda *, approved: None,
               "request_approval": lambda item: reviews.append(item.tool_call_id) or "approve"}
    with pytest.raises(ToolCallLimitExceededError):
        agent.invoke({"messages": [SystemMessage(content=initial.instructions), HumanMessage(content="task")]},
                     context=context)
    assert len(model.calls) == 2 and reviews == ["allowed"] and len(executed) == 1
    assert executed[0][1]["path"] == str(tmp_path / "allowed")

@pytest.mark.parametrize("writable", [True, False])
def test_new_protection_during_approval_stops_this_and_next_call(tmp_path, monkeypatch, writable):
    files, shell = build_builtin_presets()
    if writable:
        files = replace(files, workspace=shell.workspace)
    runs = []
    registry = _registry(runs, presets=(files, shell))
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    path = work / "protected"
    path.write_text("keep")
    call = _call("before", "write", path="protected", content="new", purpose="save")
    original = permissions._protected_paths

    def change(review):
        assert ("本次文件授权" in repr(review)) is not writable
        monkeypatch.setattr(permissions, "_protected_paths", lambda settings: (*original(settings), path))
        return "approve"

    replies, _ = _run(registry, work, [call], change)
    assert "权限边界已改变" in replies["before"].content
    replies, _ = _run(registry, work, [{**call, "id": "later"}], pytest.fail)
    assert "禁止访问" in replies["later"].content
    assert not runs and path.read_text() == "keep"


@pytest.mark.parametrize("merged", [False, True])
def test_alias_after_approval_is_not_covered_by_parent_or_default(tmp_path, merged):
    files, shell = build_builtin_presets()
    runs = []
    registry = _registry(runs, presets=(replace(files, workspace=shell.workspace), shell))
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    if merged:
        parent = tmp_path / "outside"
        parent.mkdir()
        target = parent / "item"
        request = [{"path": str(path), "access": "read_write", "reason": "fixture"} for path in (parent, target)]
        call = _call("item", "shell", command="run", permission_request={"filesystem": request})
    else:
        target = work / "item"
        call = _call("item", "write", path=str(target), content="replace", purpose="save")
    target.write_text("keep")

    def redirect(review):
        assert repr(review).count("本次文件授权") == int(merged)
        (tmp_path / "alias").hardlink_to(target)
        return "approve"

    replies, _ = _run(registry, work, [call], redirect)
    assert replies["item"].status == "error" and "链接" in replies["item"].content
    assert not runs and target.read_text() == "keep"


def test_file_grant_survives_network_projection_but_mixed_request_fails(tmp_path):
    files, shell = build_builtin_presets()
    runs, reviews = [], []
    registry = _registry(runs, presets=(files, replace(shell, allow_public_egress=False)))
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    target = tmp_path / "outside"
    fs = {"filesystem": [{"path": str(target), "access": "read_write", "reason": "export"}]}
    net = {"network": {"reason": "download"}}
    calls = [_call(key, "shell", command="Get-Content -LiteralPath './a'", permission_request=grant)
             for key, grant in [("fs", fs), ("net", net), ("both", {**fs, **net})]]
    replies, _ = _run(registry, work, calls, lambda r: reviews.append(r) or "approve")
    assert [r.tool_call_id for r in reviews] == ["fs"]
    assert all(replies[k].status == "error" and "permission_request" in replies[k].content for k in ("net", "both"))
    assert len(runs) == 1 and not runs[0][2].public_egress
    assert runs[0][2].rule_for(target).access == "read_write"
    with pytest.raises(permissions.PermissionDenied, match="联网"):
        permissions.permission_delta(permissions.builtin_policy(
            Settings(), work, defaults=replace(shell, allow_public_egress=False)
        ), fs["filesystem"], "download")
    assert "联网获批后" in prepare_execution_tools(_registry([]), tmp_path).instructions

def test_ceiling_rejects_before_approval_and_process_start(tmp_path, monkeypatch):
    files, shell = build_builtin_presets()
    runs = []
    registry = _registry(runs, presets=(files, replace(shell, documents=AccessBand("read", "read"))))
    monkeypatch.setattr(permissions, "_known_folder", lambda _: tmp_path)
    fs = [{"path": str(tmp_path / "doc"), "access": "read_write", "reason": "export"}]
    call = _call("denied", "shell", command="run", permission_request={"filesystem": fs})
    replies, _ = _run(registry, tmp_path, [call], pytest.fail)
    assert "超过权限上限" in replies["denied"].content and not runs


def test_exempt_read_rebinds_protection_before_launch(tmp_path, monkeypatch):
    target = tmp_path / "data"
    target.write_text("private")
    runs = []
    original = permissions._protected_paths
    boundaries = iter([original(Settings()), (*original(Settings()), target)])
    monkeypatch.setattr(permissions, "_protected_paths", lambda _: next(boundaries))
    call = _call("read", "read", path="data", purpose="inspect")
    replies, _ = _run(_registry(runs), tmp_path, [call], pytest.fail)
    assert "权限边界已改变" in replies["read"].content and not runs

@pytest.mark.parametrize("binding", ["equivalent", "moved", "unavailable", "public", "stop"])
def test_rebinds_before_using_a_file_grant(tmp_path, monkeypatch, binding):
    files, shell = build_builtin_presets()
    runs = []
    registry = _registry(runs, presets=(replace(files, documents=files.ordinary), shell))
    docs = tmp_path / "docs"
    docs.mkdir()
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    monkeypatch.setattr(permissions, "_known_folder", lambda _: docs)
    call = _call("a", "write", path="output", content="test", purpose="save")

    def approve(review):
        if binding == "public":
            resolve = permissions._bound_path
            public = Path.home().parent / "Public"
            monkeypatch.setattr(permissions, "_bound_path", lambda path: docs if path == public else resolve(path))
        elif binding == "stop":
            protected = permissions._protected_paths
            monkeypatch.setattr(permissions, "_protected_paths", lambda settings: (*protected(settings), work / "output"))
        else:
            new = {"equivalent": docs / ".." / docs.name, "moved": work, "unavailable": None}[binding]
            monkeypatch.setattr(permissions, "_known_folder", lambda _: new)
        return "approve"

    if binding == "stop":
        def stopped(*, approved):
            assert approved
            raise RuntimeError("session stopped")

        with pytest.raises(RuntimeError, match="session stopped"):
            _run(registry, work, [call], approve, check_start=stopped)
        assert not runs
        return
    replies, _ = _run(registry, work, [call], approve)
    if binding == "equivalent":
        assert replies["a"].status == "success" and len(runs) == 1
        assert runs[0][2].rule_for(work / "output").access == "read_write"
    else:
        assert replies["a"].status == "error" and not runs
