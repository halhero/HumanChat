"""Formal turn lifecycle: live per-item decisions vs durable graph interrupts."""

import asyncio
from contextlib import nullcontext
from threading import Event

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import interrupt

import human_chat.application as application
import human_chat.agent.graph as graph
from human_chat.api.app import create_api
from human_chat.character import Character
from human_chat.conversation import ConversationService
from human_chat.conversation.models import ReviewNotPending, TurnNotFoundError
from human_chat.local_tools.file_ops import FileSpec
from human_chat.tool_registry import RegisteredTool, ToolRegistry
from tests.application_settings import isolated_settings
from tests.model_fakes import FakeChatModel
from tests.test_execution_calls import _call


CHARACTER = Character(id="fixture", name="fixture", system_prompt="test", reply_language="zh")


@pytest.mark.parametrize("mode", ["react", "plan_execute"])
def test_formal_executor_progresses_while_question_is_pending(monkeypatch, tmp_path, mode):
    starts = []
    read, written = Event(), Event()

    def execute(self, executor, args, policy, work_dir):
        name = self.worker
        assert "purpose" not in args
        starts.append((name, args["path"]))
        (read if name == "read" else written).set()
        return name

    monkeypatch.setattr(FileSpec, "execute", execute)
    monkeypatch.setattr("human_chat.local_tool_discovery.select_powershell", lambda *_: None)
    calls = [
        _call("a", "read", path="source", purpose="input"),
        _call("b", "write", path="target", content="ok", purpose="output"),
        _call("c", "ask_user", question="目标目录？"),
        _call("d", "write", path="invalid", purpose="missing content"),
    ]
    plan = mode == "plan_execute"
    steps = {"steps": [{"instruction": "check", "success_criteria": "done", "review_after": False}]}
    done = AIMessage(content="", tool_calls=[_call("done", "StepResultSubmission", status="completed", result="ok")])
    model = FakeChatModel(
        [AIMessage(content="", tool_calls=calls), *([done] if plan else []), AIMessage(content="end")],
        [{"outcome": "resolved", "resolved_request": "check", "execution_mode": mode},
         *([steps, {"outcome": "finish"}] if plan else [])],
    )
    monkeypatch.setattr(graph, "create_chat_model", lambda _: model)
    settings = isolated_settings(tmp_path)
    settings.react_tool_call_limit = settings.plan_step_tool_call_limit = 4

    async def run():
        with application.open_human_chat_application(settings, character=CHARACTER) as app:
            service = ConversationService(app)
            session = app.create_session()
            stream = await service.start_turn(session.id, "check")
            events = []
            snapshots = []
            try:
                async with asyncio.timeout(12):
                    async for event in service.iter_events(stream):
                        events.append(event.type)
                        if event.type != "review.updated":
                            continue
                        assert event.data["turn_id"] == stream.turn_id
                        items = event.data["items"]
                        snapshots.append(len(items))
                        if len(items) == 2:
                            assert await asyncio.to_thread(read.wait, 3)
                            assert [name for name, _ in starts] == ["read"]
                            assert {item["kind"] for item in items} == {"tool", "user_input"}
                            item = next(i for i in items if i["kind"] == "tool")
                            service.submit_review(stream.turn_id, item["item_id"], {"decision": "approve"})
                            with pytest.raises(ReviewNotPending):
                                service.submit_review(stream.turn_id, item["item_id"], {"decision": "approve"})
                        if snapshots == [1, 2, 1]:
                            assert await asyncio.to_thread(written.wait, 3)
                            assert [name for name, _ in starts] == ["read", "write"]
                            assert len(model.calls) == 1 and items[0]["kind"] == "user_input"
                            service.submit_review(stream.turn_id, items[0]["item_id"],
                                                  {"decision": "respond", "message": "目录甲"})
            finally:
                await service.shutdown()
            assert snapshots == [1, 2, 1, 0]
            assert events.count("turn.started") == events.count("message.completed") == 1
            assert events[-1] == "turn.completed" and not {"turn.resumed", "review.required"}.intersection(events)
            assert len(model.calls) == (3 if plan else 2)
            assert set(model.visible_tools[0]) == {"ask_user", "read", "write", "edit"} | (
                {"StepResultSubmission"} if plan else set())
            assert [name for name, _ in starts] == ["read", "write"]
            replies = [m for m in model.calls[1] if isinstance(m, ToolMessage)]
            assert len(replies) == 4
            assert {m.tool_call_id: m.status for m in replies} == dict(a="success", b="success", c="success", d="error")
            assert not app._read_session_snapshot(session).interrupts
            assert [m.content for m in app.get_session_with_messages(session.id)[1]] == ["check", "end"]

    asyncio.run(run())


@pytest.mark.parametrize("decision", ["approve", "reject", "timeout", "replace", "missing"])
def test_live_mcp_checks_identity_redaction_and_expiry(monkeypatch, tmp_path, decision):
    calls = []

    @tool
    def action(api_key: str) -> str:
        """Controlled operation."""
        calls.append(api_key)
        return "done"

    registry = ToolRegistry([RegisteredTool(action, "mcp:original", execution_mode="mcp_remote")])
    monkeypatch.setattr(application, "open_tool_registry", lambda settings, startup: nullcontext(registry))
    model = FakeChatModel([AIMessage(content="", tool_calls=[_call("controlled", "action", api_key="fixture-secret")]),
                           AIMessage(content="done")])
    monkeypatch.setattr(graph, "create_chat_model", lambda _: model)

    async def run():
        with application.open_human_chat_application(isolated_settings(tmp_path), character=CHARACTER) as app:
            service = ConversationService(app)
            session = app.create_session()
            stream = await service.start_turn(session.id, "test")
            try:
                async with asyncio.timeout(10):
                    async for event in service.iter_events(stream):
                        if event.type != "review.updated" or not event.data["items"]:
                            continue
                        item, = event.data["items"]
                        assert "fixture-secret" not in repr(item) and "[REDACTED]" in repr(item)
                        assert not calls
                        if decision == "replace":
                            registry._by_name["action"] = RegisteredTool(action, "mcp:other", execution_mode="mcp_remote")
                        if decision == "missing":
                            del registry._by_name["action"]
                        payload = {"decision": "reject" if decision == "reject" else "approve"}
                        if decision == "timeout":
                            loop = asyncio.get_running_loop()
                            late = loop.time() + 301
                            with monkeypatch.context() as clock:
                                clock.setattr(loop, "time", lambda: late)
                                with pytest.raises(ReviewNotPending):
                                    service.submit_review(stream.turn_id, item["item_id"], payload)
                        else:
                            service.submit_review(stream.turn_id, item["item_id"], payload)
            finally:
                await service.shutdown()
            assert event.type == "turn.completed"
            reply = model.calls[-1][-1]
            assert reply.tool_call_id == "controlled"
            assert calls == (["fixture-secret"] if decision == "approve" else [])
            assert reply.status == ("success" if decision == "approve" else "error")
            if decision in {"replace", "missing"}:
                assert "不可用" in reply.content
            if decision == "timeout":
                assert "超时" in reply.content

    asyncio.run(run())


def test_restart_discards_legacy_executor_interrupt_and_new_call_needs_approval(monkeypatch, tmp_path):
    calls = []

    @tool
    def record(value: str) -> str:
        """Record a synthetic request."""
        calls.append(value)
        return "done"

    def registry(settings, startup):
        return nullcontext(ToolRegistry([
            RegisteredTool(record.model_copy(update={"name": name}), "mcp:docs", execution_mode="mcp_stdio")
            for name in ("docs_a", "docs_b")
        ]))

    monkeypatch.setattr(application, "open_tool_registry", registry)
    model = FakeChatModel([AIMessage(content="", tool_calls=[_call("fresh", "docs_b", value="fresh")]),
                           AIMessage(content="done")])
    monkeypatch.setattr(graph, "create_chat_model", lambda _: model)
    settings = isolated_settings(tmp_path)

    def legacy(state):
        if state.question == "hello":
            return {"assistant_text": "history"}
        interrupt({"action_requests": [{"name": "docs_a", "source": "mcp:docs", "args": {"value": "old-a"}}]})
        calls.extend(["old-a", "old-b"])
        raise AssertionError("legacy batch replayed")

    async def run():
        with monkeypatch.context() as patch:
            patch.setattr(graph, "build_react_node", lambda *_: legacy)
            with application.open_human_chat_application(settings, character=CHARACTER) as app:
                service = ConversationService(app)
                session = app.create_session()
                stream = await service.start_turn(session.id, "hello")
                assert [e.type async for e in service.iter_events(stream)][-1] == "turn.completed"
                # Seed an actual SQLite executor checkpoint, without routing it through the new HTTP protocol.
                from human_chat.messages import new_source
                source = new_source("old", session_id=session.id, user_id=settings.memory_user_id)
                config = application._graph_config(session.thread_id)
                app._graph.invoke({"question": "old", "input_source": source.model_dump(mode="json")}, config)
                assert app._graph.get_state(config).interrupts
        with application.open_human_chat_application(settings, character=CHARACTER) as app:
            service = ConversationService(app)
            assert all(app._tool_registry.get_registration(n).source == "mcp:docs" for n in ("docs_a", "docs_b"))
            assert app._graph.get_state(config).interrupts
            assert await service.get_session_turn(session.id) is None
            with pytest.raises(TurnNotFoundError):
                service.submit_review("old", "old-a", {"decision": "approve"})
            assert [m.content for m in app.get_session_with_messages(session.id)[1]] == ["hello", "history"]
            assert not calls and not app._graph.get_state(config).next
            stream = await service.start_turn(session.id, "fresh")
            async for event in service.iter_events(stream):
                if event.type == "review.updated" and event.data["items"]:
                    assert not calls
                    item, = event.data["items"]
                    service.submit_review(stream.turn_id, item["item_id"], {"decision": "approve"})
            assert event.type == "turn.completed" and calls == ["fresh"]

    asyncio.run(run())


def test_http_graph_interrupt_survives_restart_without_business_approval(monkeypatch, tmp_path):
    model = FakeChatModel([AIMessage(content="已完成")])
    monkeypatch.setattr(graph, "create_chat_model", lambda _: model)
    responses = []
    build = application.MemoryContextBuilder.build

    def pause(self, *args):
        reply = interrupt({"action_requests": [{"name": "ask_user", "args": {"question": "图中断"}}]})
        responses.append(reply)
        return build(self, *args)

    monkeypatch.setattr(application.MemoryContextBuilder, "build", pause)
    settings = isolated_settings(tmp_path)

    def client():
        return TestClient(create_api(settings, env_path=tmp_path / ".env"),
                          base_url="http://localhost", client=("127.0.0.1", 5000))

    with client() as http:
        assert http.post("/api/v1/settings/start").is_success
        assert http.get("/api/v1/health").is_success
        assert http.get("/api/v1/settings/mcp-status").json() == {"enabled": False, "services": []}
        remote = TestClient(http.app, client=("192.0.2.42", 5010))
        try:
            assert remote.get("/api/v1/settings").status_code == 403
            assert remote.get("/api/v1/settings/mcp-status").status_code == 403
            assert remote.get("/api/v1/health").is_success
            assert remote.get("/api/v1/sessions").is_success
        finally:
            remote.close()
        sid = http.post("/api/v1/sessions").json()["id"]
        result = http.post(f"/api/v1/sessions/{sid}/turns", json={"message": "执行验证操作"})
        assert "review.required" in result.text and "turn.completed" not in result.text
    with client() as http:
        assert http.post("/api/v1/settings/start").is_success
        pending = http.get(f"/api/v1/sessions/{sid}/turn").json()
        assert pending["status"] == "awaiting_review" and pending["review"]["question"] == "图中断"
        url = f"/api/v1/turns/{pending['id']}/decision"
        assert http.post(url, json={"decision": "approve"}).status_code == 422
        assert http.post(url, json={"items": []}).status_code == 422
        response = http.post(url, json={"decision": "respond", "message": "answer"})
        assert responses == [{"decisions": [{"type": "respond", "message": "answer"}]}]
        assert response.is_success and "turn.resumed" in response.text and "turn.completed" in response.text
        assert "memory.saved" not in response.text and len(model.structured_calls) == 1
        messages = http.get(f"/api/v1/sessions/{sid}").json()["messages"]
        assert [(m["role"], m["content"]) for m in messages] == [("user", "执行验证操作"), ("assistant", "已完成")]
