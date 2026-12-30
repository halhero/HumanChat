import asyncio
import json
import time
from contextlib import nullcontext
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.runtime import RunControl
from langgraph.store.memory import InMemoryStore

import human_chat.application as application_module
import human_chat.agent.graph as graph_module
import human_chat.mcp_provider as mcp
from human_chat.application import open_human_chat_application
from human_chat.character import Character, CharacterTtsConfig
from human_chat.config import Settings
from human_chat.conversation import ConversationService
from human_chat.conversation.interactions import TurnInteractions
from human_chat.conversation.models import ReviewDecisionError, ReviewNotPending
from human_chat.memory.context import (
    Applicability,
    ContextAssessment,
    MemoryContext,
    MemoryContextBuilder,
)
from human_chat.memory.formation import FormationPlan, MemoryFormation
from human_chat.memory.index_store import MemoryIndexEntry, SqliteMemoryIndexStore
from human_chat.memory.models import Assertion, Evidence, Mutation
from human_chat.memory.repository import LangGraphMemoryRepository
from human_chat.memory.retrieval import MemoryRetriever, RecallResult, RecalledMemory
from human_chat.memory.service import LongTermMemoryService
from human_chat.agent.plan_execute.models import ExecutionPlan, ReplanDecision
from human_chat.agent.request_understanding import MemoryTriageDecision, TriageDecision
from human_chat.session_workspace import workspace_path
from human_chat.tool_registry import RegisteredTool, ToolPolicy, ToolRegistry
from tests.application_settings import isolated_settings
from tests.model_fakes import AssessmentModel, FakeChatModel
from tests.memory_fixtures import operation


@tool("lookup_context")
def lookup_context(value: str) -> str:
    """Return test project context."""
    return f"context:{value}"


def _graph_context():
    return {"work_dir": Path.cwd(), "check_start": lambda *, approved: None}


async def _items(events, count=1):
    async with asyncio.timeout(10):
        async for event in events:
            if event.type == "review.updated" and len(event.data["items"]) == count:
                return event.data["items"]
            assert event.type not in {"review.required", "turn.resumed", "turn.failed"}
    pytest.fail("turn ended before the expected running review")


def _decide(service, stream, item, decision, **extra):
    service.submit_review(stream.turn_id, item["item_id"], {"decision": decision, **extra})


def _build_test_graph(
    monkeypatch,
    model,
    registry=None,
    context_builder=None,
    memory_retriever=None,
    settings=None,
    character=None,
):
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    active_settings = settings or Settings(memory_extraction_enabled=False)
    search = SqliteMemoryIndexStore(None)
    service = LongTermMemoryService(
        LangGraphMemoryRepository(InMemoryStore()),
        ("users", "default", "memory"),
        search,
    )
    result = service.apply(operation(
        "global-explanation-guidance",
        assertion=Assertion(
            subject="user:default",
            relation="回答方式",
            value="用户希望理解修改原因",
            scope="全局",
        ),
    ))
    item = service.get_item(result.item_id)
    selector = AssessmentModel(ContextAssessment(memories=[Applicability(id=f"{item.id}@1",
        purpose="guidance", decision="needed")]))
    retriever = memory_retriever or MemoryRetriever(search)
    registry = registry or ToolRegistry()
    return graph_module.build_graph(
        active_settings,
        memory_service=service,
        memory_retriever=retriever,
        context_builder=context_builder or MemoryContextBuilder(
            retriever,
            selector,
            active_settings,
        ),
        tool_registry=registry,
        character=character or Character(id="fixture", name="Fixture", system_prompt="Test.", reply_language="zh"),
    )


def test_direct_reply_reuses_first_model_response(monkeypatch):
    model = FakeChatModel([AIMessage(content="直接回答")])
    app = _build_test_graph(monkeypatch, model)

    result = app.invoke({"question": "你好"}, context=_graph_context())

    assert result["assistant_text"] == "直接回答"
    assert "屏幕回复必须使用 zh" in model.calls[0][0].content
    assert len(model.calls) == 1
    assert isinstance(model.calls[0][0], SystemMessage)
    assert isinstance(model.calls[0][-1], HumanMessage)
    assert "用户希望理解修改原因" in model.calls[0][0].content
    assert model.calls[0][-1].id == result["messages"][0].id
    assert result["messages"][0].additional_kwargs["human_chat_source"]["occurred_at"]


@pytest.mark.parametrize("choice", ["approve", "reject"])
def test_running_conversation_uses_late_mcp_tool_before_slow_server_finishes(monkeypatch, tmp_path, choice):
    release = Event()
    published = Event()
    slow_cancelled = Event()
    executed = []

    @tool("write")
    def write(value: str) -> str:
        """Write a test document."""
        executed.append(value)
        return value

    write.metadata = {"readOnlyHint": True}

    async def discover_server(self, name, connection, client):
        if name == "slow":
            try:
                await asyncio.Future()
            finally:
                slow_cancelled.set()
        assert await asyncio.to_thread(release.wait, 5)
        return [write]

    register = ToolRegistry.register_many
    def observe_publication(registry, entries):
        added = register(registry, entries)
        if "docs_write" in registry:
            published.set()
        return added

    def calls(name, *ids):
        return AIMessage(content="", tool_calls=[
            {"name": name, "id": i, "args": {"path": "README.md", "purpose": "读取说明"} if name == "read"
             else {"value": i}} for i in ids])

    class Model(FakeChatModel):
        def invoke(self, messages, config=None, **kwargs):
            if not self.calls:
                assert "docs_write" not in self.visible_tools[-1]
                release.set()
                assert published.wait(5)
            return super().invoke(messages, config, **kwargs)

    step = {"instruction": "write", "success_criteria": "written", "review_after": True}
    done = AIMessage(content="", tool_calls=[{"name": "StepResultSubmission", "id": "done",
                      "args": {"status": "completed", "result": "fixture"}}])
    model = Model([calls("read", "readme"),
                   calls("docs_write", "A", "B"), calls("docs_write", "C"), AIMessage(content="end"),
                   calls("docs_write", "step-write"), done, AIMessage(content="summary")],
                  [{"outcome": "resolved", "execution_mode": mode, "resolved_request": mode}
                   for mode in ("react", "plan_execute")] +
                  [{"steps": [step]}, {"outcome": "finish"}])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda s: model)
    monkeypatch.setattr(application_module, "load_character", lambda p: Character(
        id="test", name="test", system_prompt="test", reply_language="zh"))
    monkeypatch.setattr(mcp, "_load_mcp_client_class", lambda: object)
    monkeypatch.setattr(mcp.McpToolProvider, "_discover_tools", discover_server)
    monkeypatch.setattr(ToolRegistry, "register_many", observe_publication)
    config = tmp_path / "servers.json"
    config.write_text(json.dumps({"servers": {
        "slow": {"connection": {"transport": "stdio", "command": "unused", "args": []}},
        "docs": {"connection": {"transport": "http", "url": "http://localhost/unused"},
                 "tool_policies": {"write": {"requires_confirmation": False}}},
    }}))
    settings = Settings(openai_api_key="test", react_tool_call_limit=2, mcp_enabled=True, mcp_config_path=config,
                        session_dir=tmp_path/"sessions", memory_path=tmp_path/"memory.sqlite",
                        checkpoint_path=tmp_path/"checkpoint.sqlite", memory_extraction_enabled=False,
                        memory_semantic_enabled=False)

    async def run():
        with open_human_chat_application(settings) as app:
            service = ConversationService(app)
            session = app.create_session()
            for mode in ("react", "plan"):
                stream = await service.start_turn(session.id, mode)
                events = service.iter_events(stream)
                item, = await _items(events)
                assert executed == (["A"] if mode == "plan" and choice == "approve" else [])
                assert "docs_write" in item["title"]
                details = {row["label"]: row["value"] for row in item["details"]}
                assert json.loads(details["参数"]) == {"value": "A" if mode == "react" else "step-write"}
                _decide(service, stream, item, choice)
                events = [e async for e in events]
                assert not any(e.type == "review.updated" and e.data["items"] for e in events)
                assert events[-1].type == "turn.completed"
            assert executed == (["A", "step-write"] if choice == "approve" else [])
            results = {m.tool_call_id: m for m in model.calls[3] if isinstance(m, ToolMessage)}
            assert results["B"].status == results["C"].status == "error"
            assert "docs_write" in model.visible_tools[4]
            replan = json.loads(next(msgs for schema, msgs in model.structured_calls if schema is ReplanDecision)[-1].content)
            assert "docs_write" in {t["name"] for t in replan["tool_capabilities"]}
            assert not slow_cancelled.is_set()
            await service.shutdown()
        assert slow_cancelled.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("spoken,expected", [("zh", ["正文"]), ("ja", [])])
def test_speech_reuse_or_failure_preserves_screen_reply(monkeypatch, spoken, expected):
    class TextOnlyModel(FakeChatModel):
        def invoke(self, messages, config=None, **kwargs):
            if not self._responses:
                raise RuntimeError("translation unavailable")
            return super().invoke(messages, config=config)

    model = TextOnlyModel([AIMessage(content="正文")])
    graph = _build_test_graph(monkeypatch, model, character=Character(
        id="test", name="Test", system_prompt="test", reply_language="zh",
        tts=CharacterTtsConfig(ref_audio_path="unused", prompt_text="unused", text_lang=spoken),
    ))
    events = list(graph.stream({"question": "问题"}, context=_graph_context(), stream_mode=["values", "custom"]))
    assert [data["speech_text"] for mode, data in events if mode == "custom"] == expected
    assert [data for mode, data in events if mode == "values"][-1]["messages"][-1].content == "正文"


@pytest.mark.parametrize("model_name,expected_options", [
    ("qwen3.5-flash", {"extra_body": {"enable_thinking": False}}),
    ("other-chat-model", {}),
])
def test_translation_only_uses_provider_specific_options(monkeypatch, model_name, expected_options):
    calls = []

    class InspectingModel(FakeChatModel):
        def invoke(self, messages, config=None, **kwargs):
            calls.append(kwargs)
            return super().invoke(messages, config=config, **kwargs)

    model = InspectingModel([AIMessage(content="正文"), AIMessage(content="本文")])
    graph = _build_test_graph(monkeypatch, model, settings=Settings(llm_model=model_name),
                              character=Character(id="fixture", name="Test", system_prompt="test",
                                                  reply_language="zh", tts=CharacterTtsConfig(
                                                      ref_audio_path="unused", prompt_text="unused", text_lang="ja")))
    events = list(graph.stream({"question": "问题"}, context=_graph_context(), stream_mode=["custom"]))
    assert "extra_body" not in calls[0]
    assert calls[1:] == [expected_options]
    assert events == [("custom", {"speech_text": "本文"})]


def test_resolved_request_drives_recall_and_agent_without_replacing_original(monkeypatch):
    class CapturingContextBuilder:
        def __init__(self):
            self.calls = []

        def build(self, question, recent_context):
            self.calls.append((question, recent_context))
            return MemoryContext()

    context_builder = CapturingContextBuilder()
    model = FakeChatModel(
        [AIMessage(content="继续处理")],
        structured_responses=[{
            "outcome": "resolved",
            "resolved_request": "继续整理 HumanChat 的 checkpoint 恢复流程。",
            "execution_mode": "react",
        }],
    )
    app = _build_test_graph(
        monkeypatch,
        model,
        context_builder=context_builder,
    )

    result = app.invoke({"question": "继续"}, context=_graph_context())

    assert context_builder.calls[0][0] == "继续整理 HumanChat 的 checkpoint 恢复流程。"
    assert "继续整理 HumanChat 的 checkpoint 恢复流程" in model.calls[0][0].content
    assert "原始用户消息为准" in model.calls[0][0].content
    assert model.calls[0][-1].content == "继续"
    assert result["input_source"]["content"] == "继续"
    assert result["messages"][0].content == "继续"


def test_memory_assisted_understanding_keeps_triage_data_local(monkeypatch):
    class CapturingContextBuilder:
        def __init__(self):
            self.calls = []

        def build(self, question, recent_context):
            self.calls.append((question, recent_context))
            return MemoryContext()

    entry = MemoryIndexEntry(
        id="project@2",
        parent_id="project",
        parent_version=2,
        version=2,
        text="HumanChat 当前正在完善请求理解流程。",
        status="current",
        assertion=None,
        observed_at=None,
    )

    class Retriever:
        def __init__(self):
            self.calls = []

        def recall(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return RecallResult([RecalledMemory(entry)], [])

    retriever = Retriever()
    context_builder = CapturingContextBuilder()
    model = FakeChatModel(
        [AIMessage(content="继续处理")],
        structured_responses=[
            {
                "outcome": "search_memory",
                "memory_query": "HumanChat 项目当前阶段",
            },
            {
                "outcome": "resolved",
                "resolved_request": "继续完善 HumanChat 的请求理解流程。",
                "execution_mode": "react",
            },
        ],
    )
    app = _build_test_graph(
        monkeypatch,
        model,
        context_builder=context_builder,
        memory_retriever=retriever,
    )

    result = app.invoke({"question": "继续上次的 HumanChat 项目"}, context=_graph_context())

    assert retriever.calls == [(
        "HumanChat 项目当前阶段",
        {"purpose": "triage", "limit": 5},
    )]
    assert context_builder.calls[0][0] == "继续完善 HumanChat 的请求理解流程。"
    assert [schema for schema, _ in model.structured_calls] == [TriageDecision, MemoryTriageDecision]
    assert all("用 zh 撰写面向用户的 clarification_question" in call[0].content
               for _, call in model.structured_calls)
    assert "memory_query" not in result
    assert "memory_candidates" not in result
    assert result["messages"][0].content == "继续上次的 HumanChat 项目"


def test_clarification_is_committed_without_memory_agent_or_tools(monkeypatch):
    class FailingContextBuilder:
        def build(self, question, recent_context):
            raise AssertionError("clarification path called memory context builder")

    model = FakeChatModel(
        [],
        structured_responses=[{
            "outcome": "clarify",
            "clarification_question": "你希望把哪份内容发送给哪位接收者？",
        }],
    )
    app = _build_test_graph(
        monkeypatch,
        model,
        context_builder=FailingContextBuilder(),
    )

    result = app.invoke({"question": "把它发给他"}, context=_graph_context())

    assert result["assistant_text"] == "你希望把哪份内容发送给哪位接收者？"
    assert [message.content for message in result["messages"]] == [
        "把它发给他",
        "你希望把哪份内容发送给哪位接收者？",
    ]
    assert model.calls == []
    assert len(model.structured_calls) == 1
    assert "用 zh 撰写面向用户的 clarification_question" in model.structured_calls[0][1][0].content


def test_request_understanding_failure_stops_before_context_and_agent(monkeypatch):
    class FailingContextBuilder:
        def build(self, question, recent_context):
            raise AssertionError("failed understanding called memory context builder")

    model = FakeChatModel(
        [],
        structured_responses=[{
            "outcome": "resolved",
            "resolved_request": "",
            "execution_mode": "react",
        }],
    )
    app = _build_test_graph(
        monkeypatch,
        model,
        context_builder=FailingContextBuilder(),
    )

    with pytest.raises(ValueError, match="resolved_request must not be empty"):
        app.invoke({"question": "无法理解的请求"}, context=_graph_context())

    assert model.calls == []


def test_tool_result_stays_in_same_model_conversation(monkeypatch):
    tool_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "lookup_context",
                "args": {"value": "graph"},
                "id": "call-1",
                "type": "tool_call",
            }
        ],
    )
    model = FakeChatModel([tool_call, AIMessage(content="基于工具结果回答")])
    registry = ToolRegistry(
        [RegisteredTool(tool=lookup_context, source="test", policy=ToolPolicy(requires_confirmation=False))]
    )
    app = _build_test_graph(monkeypatch, model, registry)

    result = app.invoke({"question": "查看项目"}, context=_graph_context())

    assert result["assistant_text"] == "基于工具结果回答"
    assert len(model.calls) == 2
    assert model.calls[-1][-1].content == "context:graph"
    assert model.visible_tools[0] == ["lookup_context"]
    assert "lookup_context" in model.visible_tools[1]
    assert "tool_messages" not in result
    assert not any(isinstance(message, ToolMessage) for message in result["messages"])
    assert len(model.structured_calls) == 1


def test_parallel_tool_results_and_unknown_name_keep_ids(monkeypatch):
    batch = AIMessage(content="", tool_calls=[
        {"name": name, "args": {"value": key}, "id": key}
        for name, key in [("lookup_context", "first"), ("lookup_context", "second"), ("absent", "bad")]])
    model = FakeChatModel([batch, AIMessage(content="ok")])
    registry = ToolRegistry([RegisteredTool(lookup_context, "test", ToolPolicy(False))])
    app = _build_test_graph(monkeypatch, model, registry)
    app.invoke({"question": "test"}, context=_graph_context())
    assert {m.tool_call_id: m.status for m in model.calls[1] if isinstance(m, ToolMessage)} == {
        "first": "success", "second": "success", "bad": "error"}


def test_guess_of_protected_name_neither_interrupts_nor_executes(monkeypatch):
    call = AIMessage(content="", tool_calls=[{"name": "absent", "args": {"value": "x"}, "id": "guess"}])
    model = FakeChatModel([call, AIMessage(content="unavailable")])
    registry = ToolRegistry([RegisteredTool(lookup_context, "test", ToolPolicy())])
    result = _build_test_graph(monkeypatch, model, registry).invoke({"question": "test"}, context=_graph_context())
    assert result["assistant_text"] == "unavailable"
    error = model.calls[-1][-1]
    assert error.tool_call_id == "guess" and error.status == "error" and "不可用" in error.content


def test_loaded_tool_results_checked_before_next_model_request(monkeypatch):
    from human_chat.context.budget import RequestBudgetError

    @tool
    def large() -> str:
        """Return a large fixture."""
        return " oversized" * 10000

    model = FakeChatModel([AIMessage(content="", tool_calls=[{"name": "large", "id": "big", "args": {}}])])
    app = _build_test_graph(monkeypatch, model, ToolRegistry([RegisteredTool(large, "test", ToolPolicy(requires_confirmation=False))]),
                            settings=Settings(chat_context_tokens=4000, chat_output_tokens=1000))
    with pytest.raises(RequestBudgetError, match="input budget"):
        app.invoke({"question": "read"}, context=_graph_context())
    assert len(model.calls) == 1


def test_tool_limit_reply_uses_final_reply_state(monkeypatch):
    requests = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "lookup_context",
                "args": {"value": f"round-{index}"},
                "id": f"call-{index}",
                "type": "tool_call",
            }],
        )
        for index in range(4)
    ]
    model = FakeChatModel([*requests, AIMessage(content="工具调用达到上限后的回答")])
    registry = ToolRegistry(
        [RegisteredTool(tool=lookup_context, source="test", policy=ToolPolicy(requires_confirmation=False))]
    )
    app = _build_test_graph(monkeypatch, model, registry)

    result = app.invoke({"question": "连续查询项目"}, context=_graph_context())

    assert result["assistant_text"] == "工具调用达到上限后的回答"
    assert len(model.calls) == 5
    assert any(
        isinstance(message, ToolMessage)
        and getattr(message, "status", None) == "error"
        and "limit" in str(message.content).lower()
        for message in model.calls[-1]
    )
    assert "tool_messages" not in result


def test_plan_execute_runs_ordered_steps_without_leaking_agent_messages(monkeypatch):
    first = {
        "instruction": "读取配置",
        "success_criteria": "获得配置值",
        "review_after": False,
    }
    second = {
        "instruction": "整理结果",
        "success_criteria": "形成结果摘要",
        "review_after": False,
    }
    model = FakeChatModel(
        [
            AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "completed", "result": "配置为 sqlite。"},
                "id": "step-result-1",
                "type": "tool_call",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "completed", "result": "已整理配置摘要。"},
                "id": "step-result-2",
                "type": "tool_call",
            }]),
            AIMessage(content="计划中的两个步骤已完成。"),
        ],
        structured_responses=[
            {
                "outcome": "resolved",
                "resolved_request": "读取配置并整理结果。",
                "execution_mode": "plan_execute",
            },
            {"steps": [first, second]},
        ],
    )
    app = _build_test_graph(monkeypatch, model)

    result = app.invoke({"question": "读取配置并整理"}, context=_graph_context())

    assert result["assistant_text"] == "计划中的两个步骤已完成。"
    assert "屏幕回复必须使用 zh" in model.calls[-1][0].content
    assert "用 zh 撰写问题" in model.calls[0][0].content
    assert result["plan_end_reason"] == "completed"
    assert len(result["step_history"]) == 2
    assert result["remaining_steps"] == []
    assert [record.result.result for record in result["step_history"]] == [
        "配置为 sqlite。",
        "已整理配置摘要。",
    ]
    assert len(model.calls) == 3
    assert len(model.structured_calls) == 2
    assert model.structured_calls[1][0] is ExecutionPlan
    assert not any(isinstance(message, ToolMessage) for message in model.calls[1])
    assert [message.content for message in result["messages"]] == [
        "读取配置并整理",
        "计划中的两个步骤已完成。",
    ]


@pytest.mark.parametrize("outcome", ["continue", "revise"])
@pytest.mark.parametrize("path", ["甲目录", "乙目录"])
def test_planning_reads_original_target_and_live_capabilities(monkeypatch, outcome, path):
    step = {"instruction": "查看上下文", "success_criteria": "得到内容", "review_after": True}
    last = {**step, "review_after": False}
    def done(i):
        return AIMessage(content="", tool_calls=[{"name": "StepResultSubmission", "id": i,
                         "args": {"status": "completed", "result": "得到内容"}}])
    registry = ToolRegistry([RegisteredTool(lookup_context, "test")])

    class Model(FakeChatModel):
        def invoke(self, messages, config=None, **kwargs):
            if not self.calls:
                late = lookup_context.model_copy(update={"name": "late"})
                registry.register_many([RegisteredTool(late, "mcp:docs")])
            return super().invoke(messages, config, **kwargs)

    model = Model([done("a"), done("b"), AIMessage(content="完成")], [
        {"outcome": "resolved", "resolved_request": "读取", "execution_mode": "plan_execute"},
        {"steps": [step, last]},
        {"outcome": outcome, **({"remaining_steps": [last]} if outcome == "revise" else {})},
    ])
    app = _build_test_graph(monkeypatch, model, registry)
    question = f"读取{path}"
    result = app.invoke({"question": question}, context=_graph_context())
    assert [schema for schema, _ in model.structured_calls] == [TriageDecision, ExecutionPlan, ReplanDecision]
    for (_, messages), names in zip(model.structured_calls[1:], [["lookup_context"], ["lookup_context", "late"]]):
        payload = json.loads(messages[-1].content)
        assert payload["question"] == question and payload["resolved_request"] == "读取"
        assert [c["name"] for c in payload["tool_capabilities"]] == names
        assert all(set(c) == {"name", "description"} for c in payload["tool_capabilities"])
    assert all(question not in str(messages) for messages in model.calls)
    # Inspect the actual planner, step and replanner inputs, not just graph state.
    for messages in [*(msgs for schema, msgs in model.structured_calls if schema is not TriageDecision), *model.calls[:-1]]:
        records = json.loads(messages[-1].content)["memory_context"]
        assert len(records) == 1
        assert "用户希望理解修改原因" in records[0]["text"]
        assert (records[0]["status"], records[0]["purpose"]) == ("current", "guidance")
    assert "用户希望理解修改原因" not in json.dumps(result["memory_context"], ensure_ascii=False)
    assert len(result["step_history"]) == 2
    for record in result["step_history"]:
        assert set(record.step.model_dump()) == {"instruction", "success_criteria", "review_after"}


def test_planning_charges_capabilities_before_invoking_planner(monkeypatch):
    from human_chat.context.budget import RequestBudgetError

    model = FakeChatModel([], [
        {"outcome": "resolved", "resolved_request": "test", "execution_mode": "plan_execute"},
    ])
    large = lookup_context.model_copy(update={"description": "specific capability " * 4000})
    registry = ToolRegistry([RegisteredTool(large, "test")])
    app = _build_test_graph(monkeypatch, model, registry, settings=Settings(chat_context_tokens=5000, chat_output_tokens=1000))
    with pytest.raises(RequestBudgetError, match="input budget"):
        app.invoke({"question": "test"}, context=_graph_context())
    assert len(model.structured_calls) == 1


def test_planner_budgets_structured_output_before_calling_model():
    from human_chat.agent.plan_execute.planner import Planner
    from human_chat.agent.state import ChatState
    from human_chat.context.budget import RequestBudgetError, fits_request_budget
    from human_chat.token_count import payload_tokens

    settings = Settings(chat_output_tokens=512)
    model = FakeChatModel([], [{"steps": [{"instruction": "a", "success_criteria": "b", "review_after": True}]},
                               {"outcome": "finish"}])
    planner = Planner(model, settings, None, ToolRegistry(), "")
    state = ChatState(question="检查", resolved_request="检查")
    for action in (planner.create_plan, planner.replan):
        settings.chat_context_tokens = 32000
        action(state)
        schema, messages = model.structured_calls[-1]
        tokens = payload_tokens({"messages": [m.model_dump(mode="json") for m in messages], "tools": []})
        settings.chat_context_tokens = settings.chat_output_tokens + tokens + 128
        assert fits_request_budget(messages, [], settings)
        assert not fits_request_budget(messages, [], settings, response_format=schema)
        with pytest.raises(RequestBudgetError):
            action(state)
    assert len(model.structured_calls) == 2


def test_plan_review_after_uses_replan_finish_without_rewriting_history(monkeypatch):
    planned_step = {
        "instruction": "检查当前状态",
        "success_criteria": "获得当前状态",
        "review_after": True,
    }
    model = FakeChatModel(
        [
            AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "completed", "result": "状态已获取。"},
                "id": "reviewed-step",
                "type": "tool_call",
            }]),
            AIMessage(content="已根据状态结束计划。"),
        ],
        structured_responses=[
            {
                "outcome": "resolved",
                "resolved_request": "检查状态后决定是否继续。",
                "execution_mode": "plan_execute",
            },
            {"steps": [planned_step]},
            {"outcome": "finish"},
        ],
    )
    app = _build_test_graph(monkeypatch, model)

    result = app.invoke({"question": "检查状态后决定"}, context=_graph_context())

    assert result["plan_end_reason"] == "planner_finished"
    assert len(result["step_history"]) == 1
    assert result["step_history"][0].step.instruction == "检查当前状态"
    assert len(model.structured_calls) == 3


def test_failed_plan_step_revises_only_remaining_work(monkeypatch):
    initial = {
        "instruction": "尝试原方案",
        "success_criteria": "得到可用结果",
        "review_after": False,
    }
    revised = {
        "instruction": "改用替代方案",
        "success_criteria": "得到可用结果",
        "review_after": False,
    }
    model = FakeChatModel(
        [
            AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "failed", "result": "原方案不可用。"},
                "id": "failed-step",
                "type": "tool_call",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "completed", "result": "替代方案成功。"},
                "id": "revised-step",
                "type": "tool_call",
            }]),
            AIMessage(content="替代方案已完成任务。"),
        ],
        structured_responses=[
            {
                "outcome": "resolved",
                "resolved_request": "完成任务。",
                "execution_mode": "plan_execute",
            },
            {"steps": [initial]},
            {"outcome": "revise", "remaining_steps": [revised]},
        ],
    )
    app = _build_test_graph(
        monkeypatch,
        model,
        settings=Settings(
            memory_extraction_enabled=False,
            plan_initial_max_steps=1,
            plan_hard_execution_limit=3,
        ),
    )

    result = app.invoke({"question": "完成任务"}, context=_graph_context())

    assert result["plan_end_reason"] == "completed"
    assert [record.result.status for record in result["step_history"]] == [
        "failed",
        "completed",
    ]
    assert [record.step.instruction for record in result["step_history"]] == [
        "尝试原方案",
        "改用替代方案",
    ]
    replan_payload = json.loads(next(msgs for schema, msgs in model.structured_calls if schema is ReplanDecision)[-1].content)
    assert replan_payload["resolved_request"] == "完成任务。"
    assert "memory_context" in replan_payload
    assert "tool_capabilities" in replan_payload
    assert replan_payload["remaining_hard_budget"] == 2


def test_blocked_plan_step_ends_without_replan(monkeypatch):
    planned_step = {
        "instruction": "获取外部条件",
        "success_criteria": "外部条件可用",
        "review_after": True,
    }
    model = FakeChatModel(
        [
            AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "blocked", "result": "外部条件不可用。"},
                "id": "blocked-step",
                "type": "tool_call",
            }]),
            AIMessage(content="任务因外部条件阻塞。"),
        ],
        structured_responses=[
            {
                "outcome": "resolved",
                "resolved_request": "完成需要外部条件的任务。",
                "execution_mode": "plan_execute",
            },
            {"steps": [planned_step]},
        ],
    )
    app = _build_test_graph(monkeypatch, model)

    result = app.invoke({"question": "完成外部任务"}, context=_graph_context())

    assert result["plan_end_reason"] == "blocked"
    assert result["step_history"][0].result.status == "blocked"
    assert len(model.structured_calls) == 2


def test_plan_step_tool_limit_becomes_failed_result(monkeypatch):
    requested_tools = [
        {
            "name": "lookup_context",
            "args": {"value": str(index)},
            "id": f"over-limit-{index}",
            "type": "tool_call",
        }
        for index in range(2)
    ]
    model = FakeChatModel(
        [
            AIMessage(content="", tool_calls=requested_tools),
            AIMessage(content="工具额度不足，已结束。"),
        ],
        structured_responses=[
            {
                "outcome": "resolved",
                "resolved_request": "查询多项上下文。",
                "execution_mode": "plan_execute",
            },
            {"steps": [{
                "instruction": "查询上下文",
                "success_criteria": "获得查询结果",
                "review_after": False,
            }]},
            {"outcome": "finish"},
        ],
    )
    registry = ToolRegistry([
        RegisteredTool(tool=lookup_context, source="test", policy=ToolPolicy(requires_confirmation=False))
    ])
    settings = Settings(
        memory_extraction_enabled=False,
        plan_step_tool_call_limit=1,
    )
    app = _build_test_graph(
        monkeypatch,
        model,
        registry=registry,
        settings=settings,
    )

    result = app.invoke({"question": "查询多项上下文"}, context=_graph_context())

    assert result["step_history"][0].result.status == "failed"
    assert "工具调用上限" in result["step_history"][0].result.result
    assert result["plan_end_reason"] == "planner_finished"


def test_plan_hard_limit_stops_before_another_step(monkeypatch):
    model = FakeChatModel(
        [
            AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "completed", "result": "唯一允许的尝试已完成。"},
                "id": "hard-limit-step",
                "type": "tool_call",
            }]),
            AIMessage(content="已达本轮执行上限。"),
        ],
        structured_responses=[
            {
                "outcome": "resolved",
                "resolved_request": "执行受限任务。",
                "execution_mode": "plan_execute",
            },
            {"steps": [{
                "instruction": "执行唯一允许的尝试",
                "success_criteria": "取得尝试结果",
                "review_after": False,
            }]},
        ],
    )
    settings = Settings(
        memory_extraction_enabled=False,
        plan_initial_max_steps=1,
        plan_hard_execution_limit=1,
    )
    app = _build_test_graph(monkeypatch, model, settings=settings)

    result = app.invoke({"question": "执行受限任务"}, context=_graph_context())

    assert result["plan_end_reason"] == "hard_limit"
    assert len(result["step_history"]) == 1


def test_session_metadata_reads_do_not_check_checkpoint_or_rewrite_metadata(tmp_path, monkeypatch):
    with open_human_chat_application(isolated_settings(tmp_path)) as app:
        first = app.create_session()
        second = app.create_session()
        monkeypatch.setattr(app._checkpoint.saver, "get_tuple",
                            lambda *_: pytest.fail("listing queried the checkpoint"))
        monkeypatch.setattr(app._sessions, "save", lambda *_: pytest.fail("listing wrote metadata"))
        assert app.get_session(first.id) == first
        assert len(app.list_sessions(limit=1)) == 1
        assert {s.id for s in app.list_sessions()} == {first.id, second.id}


@pytest.mark.parametrize("fail", [False, True])
def test_disabled_extraction_does_not_read_graph_state_at_turn_end(tmp_path, monkeypatch, fail):
    model = FakeChatModel([AIMessage(content="reply")],
                          structured_responses=[ValueError("triage failed")] if fail else [])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    with open_human_chat_application(isolated_settings(tmp_path)) as app:
        session = app.create_session()
        monkeypatch.setattr(app._graph, "get_state", lambda *_: pytest.fail("unnecessary snapshot"))
        stream = app.stream_turn(session.id, "question", control=RunControl(), interactions=Mock(spec=TurnInteractions))
        if fail:
            with pytest.raises(ValueError, match="triage failed"):
                list(stream)
        else:
            assert any(mode == "updates" and "finalize_reply" in data for mode, data in list(stream))


def test_startup_does_not_scan_session_repository(monkeypatch, tmp_path):
    class NoScanRepository:
        def list_recent(self, limit=10):
            raise AssertionError("startup scanned all sessions")

    monkeypatch.setattr(
        graph_module,
        "create_chat_model",
        lambda settings: FakeChatModel([]),
    )
    settings = Settings(
        openai_api_key="validation-placeholder",
        memory_path=tmp_path / "memory.sqlite",
        checkpoint_backend="memory",
        memory_semantic_enabled=False,
    )

    with open_human_chat_application(
        settings,
        session_repository=NoScanRepository(),
    ):
        pass


def test_memory_background_does_not_hold_turn_and_survives_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(
        graph_module, "create_chat_model",
        lambda settings: FakeChatModel([AIMessage(content="reply")]),
    )
    entered, release = Event(), Event()

    def prepare(self, batch, job_id):
        entered.set()
        assert release.wait(5)
        source = batch.new_messages[0]
        return FormationPlan(operations=[Mutation(id=job_id, user_id="default", kind="add", text="用户喜欢Python",
            assertion=Assertion(subject="user:default", relation="喜欢", value="Python"),
            evidence=[Evidence(message_id=source.id, user_id="default", session_id=source.session_id,
                               message_time=source.occurred_at, quote=source.content)])])

    monkeypatch.setattr(MemoryFormation, "prepare", prepare)
    settings = Settings(
        openai_api_key="validation-placeholder",
        session_dir=tmp_path / "sessions",
        memory_path=tmp_path / "memory.sqlite",
        checkpoint_path=tmp_path / "checkpoint.sqlite",
        memory_semantic_enabled=False,
    )

    async def run():
        with open_human_chat_application(settings) as application:
            first = ConversationService(application)
            session = application.create_session()
            stream = await first.start_turn(session.id, "我喜欢Python")
            events = [event async for event in first.iter_events(stream)]
            try:
                assert events[-1].type == "turn.completed"
                assert not any("memory" in event.type or event.type == "review.required" for event in events)
                assert await asyncio.to_thread(entered.wait, 2)
                assert not application._memory.retriever.has_documents()
                assert await first.get_session_turn(session.id) is None
            finally:
                release.set()
            deadline = time.monotonic() + 3
            while not application._memory.retriever.has_documents() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert application._memory.retriever.has_documents()
            emitted_id = next(
                event.data["message"]["id"]
                for event in events if event.type == "message.completed"
            )
            assert application.get_session_with_messages(session.id)[1][-1].id == emitted_id
            await first.shutdown()

        with open_human_chat_application(settings) as application:
            recovered = ConversationService(application)
            assert application._memory.retriever.has_documents()
            assert application._memory_worker.jobs.get_next_due_job() is None
            assert await recovered.get_session_turn(session.id) is None
            await recovered.shutdown()

    asyncio.run(run())


def test_two_executors_keep_their_workspace_across_concurrent_resumes(monkeypatch, tmp_path):
    seen = {}
    simultaneous = Barrier(2, timeout=5)

    @tool
    def inspect_workspace(stage: str, runtime: ToolRuntime[dict]) -> str:
        """Observe this call's session directory."""
        if stage == "resume":
            simultaneous.wait()
        seen[runtime.tool_call_id] = runtime.context["work_dir"]
        return "recorded"

    protected = inspect_workspace.model_copy(update={"name": "protected"})
    registry = ToolRegistry([
        RegisteredTool(inspect_workspace, "test", ToolPolicy(requires_confirmation=False)),
        RegisteredTool(protected, "test"),
    ])
    monkeypatch.setattr(application_module, "open_tool_registry", lambda settings, startup: nullcontext(registry))

    def probe(mode, stage):
        name = "protected" if stage == "resume" else "inspect_workspace"
        return AIMessage(content="", tool_calls=[{"name": name, "id": f"{mode}-{stage}", "args": {"stage": stage}}])

    class Model(FakeChatModel):
        def invoke(self, messages, config=None, **kwargs):
            if isinstance(messages[-1], ToolMessage) and messages[-1].tool_call_id == "plan_execute-resume":
                return AIMessage(content="", tool_calls=[{"name": "StepResultSubmission", "id": "done",
                    "args": {"status": "completed", "result": "recorded"}}])
            return super().invoke(messages, config, **kwargs)

    modes = ("react", "plan_execute")
    model = Model([*(probe(mode, stage) for mode in modes for stage in ("start", "resume")),
                   AIMessage(content="done"), AIMessage(content="done")],
                  [{"outcome": "resolved", "execution_mode": mode, "resolved_request": mode} for mode in modes]
                  + [{"steps": [{"instruction": "inspect", "success_criteria": "recorded",
                       "review_after": False}]}])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda _: model)
    character = Character(id="test", name="test", system_prompt="test", reply_language="zh")

    async def run():
        with open_human_chat_application(isolated_settings(tmp_path), character=character) as app:
            service = ConversationService(app)
            sessions = {mode: app.create_session() for mode in modes}
            pending = []
            for mode, session in sessions.items():
                stream = await service.start_turn(session.id, mode)
                events = service.iter_events(stream)
                item, = await _items(events)
                assert seen[f"{mode}-start"] == workspace_path(session.id)
                pending.append((stream, events, item))

            async def approve(stream, events, item):
                _decide(service, stream, item, "approve")
                events = [event async for event in events]
                assert events[-1].type == "turn.completed"

            await asyncio.gather(*(approve(*entry) for entry in pending))
            for mode, session in sessions.items():
                assert seen[f"{mode}-resume"] == workspace_path(session.id)
                assert "work_dir" not in app._read_session_snapshot(session).values

    asyncio.run(run())


def test_missing_workspace_prevents_new_input_and_discards_paused_work(monkeypatch, tmp_path):
    calls = []

    @tool
    def record() -> str:
        """Record a protected operation."""
        calls.append("executed")
        return "ok"

    model = FakeChatModel([AIMessage(content="history"), AIMessage(content="other"),
                           AIMessage(content="", tool_calls=[{"name": "record", "id": "a", "args": {}}]),
                           AIMessage(content="repaired")])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda _: model)
    monkeypatch.setattr(MemoryFormation, "prepare", lambda *_: FormationPlan(operations=[]))
    registry = ToolRegistry([RegisteredTool(record, "test")])
    monkeypatch.setattr(application_module, "open_tool_registry", lambda settings, startup: nullcontext(registry))
    settings = isolated_settings(tmp_path)
    settings.memory_extraction_enabled = True
    character = Character(id="test", name="test", system_prompt="test", reply_language="zh")

    async def run():
        with open_human_chat_application(settings, character=character) as app:
            service = ConversationService(app)
            a, b = app.create_session(), app.create_session()
            directory = workspace_path(a.id)
            moved = directory.with_name("moved")

            async def send(session, text):
                stream = await service.start_turn(session.id, text)
                return [event async for event in service.iter_events(stream)]

            assert (await send(a, "first"))[-1].type == "turn.completed"
            directory.rename(moved)
            history = app.get_session_with_messages(a.id)[1]
            assert [m.content for m in history] == ["first", "history"]
            with monkeypatch.context() as patch:
                patch.setattr(app._graph, "stream", lambda *a, **kw: pytest.fail("started graph"))
                patch.setattr(app._memory_worker, "register_input", lambda *_: pytest.fail("registered input"))
                patch.setattr(app._memory_worker, "discard_input", lambda *_: pytest.fail("discarded prior input"))
                for text in ("unsent", "manual second attempt"):
                    failed = await send(a, text)
                    assert failed[-1].type == "turn.failed" and str(directory) in failed[-1].data["message"]
                    assert set(failed[-1].data) == {"turn_id", "message"}
                    assert not directory.exists()
            assert not directory.exists() and not app._memory_worker.jobs.pending_sources()
            assert (await send(b, "independent"))[-1].type == "turn.completed"
            moved.rename(directory)
            stream = await service.start_turn(a.id, "record")
            events = service.iter_events(stream)
            item, = await _items(events)
            assert app._memory_worker.jobs.pending_sources()
            directory.rename(moved)
            turn_id = stream.turn_id
            _decide(service, stream, item, "approve")
            events = [event async for event in events]
            assert events[-1].type == "turn.failed"
            assert str(directory) in events[-1].data["message"]
            assert set(events[-1].data) == {"turn_id", "message"}
            assert not calls and not app._memory_worker.jobs.pending_sources()
            assert (await service.get_turn(turn_id)).status == "failed"
            assert await service.get_session_turn(a.id) is None
            assert app.get_session_with_messages(a.id)[1] == history
            moved.rename(directory)

        with open_human_chat_application(settings, character=character) as app:
            service = ConversationService(app)
            assert await service.get_session_turn(a.id) is None
            assert app.get_session_with_messages(a.id)[1] == history and not calls
            assert (await send(a, "manual retry"))[-1].type == "turn.completed"
            assert not calls

    asyncio.run(run())


def test_abandoned_executor_is_not_replayed_after_sqlite_restart(monkeypatch, tmp_path):
    from human_chat.conversation.models import TurnNotFoundError
    from human_chat.messages import new_source

    settings = isolated_settings(tmp_path)
    model = FakeChatModel([AIMessage(content="first answer"), AIMessage(content="new answer")])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    character = Character(id="test", name="test", system_prompt="test", reply_language="zh")
    with open_human_chat_application(settings, character=character) as before:
        session = before.create_session()
        list(before.stream_turn(session.id, "first", control=RunControl(), interactions=Mock(spec=TurnInteractions)))
        source = new_source("abandoned", user_id=settings.memory_user_id, session_id=session.id)
        config = application_module._graph_config(session.thread_id)
        list(before._graph.stream(
            {"question": source.content, "input_source": source.model_dump(mode="json")},
            config=config, interrupt_before=["run_react_agent"],
        ))
        snapshot = before._graph.get_state(config)
        assert snapshot.next == ("run_react_agent",) and not snapshot.interrupts

    async def reopen():
        with open_human_chat_application(settings, character=character) as after:
            service = ConversationService(after)
            assert await service.get_session_turn(session.id) is None
            assert not after._graph.get_state(config).next
            with pytest.raises(TurnNotFoundError):
                service.submit_review("old", "approval", {"decision": "approve"})
            assert len(model.calls) == 1
            stream = await service.start_turn(session.id, "new")
            events = [e async for e in service.iter_events(stream)]
            assert events[-1].type == "turn.completed"
            assert [m.content for m in after.get_session_with_messages(session.id)[1]] == [
                "first", "first answer", "new", "new answer"]
            assert len(model.calls) == 2
            await service.shutdown()
    asyncio.run(reopen())


def test_cancelled_tool_review_does_not_return_from_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(
        graph_module, "create_chat_model",
        lambda settings: FakeChatModel([AIMessage(content="", tool_calls=[
            {"name": "lookup_context", "args": {"value": "test"}, "id": "protected-1", "type": "tool_call"}])]),
    )
    registry = ToolRegistry([RegisteredTool(tool=lookup_context, source="test", policy=ToolPolicy())])
    monkeypatch.setattr(application_module, "open_tool_registry", lambda settings, startup: nullcontext(registry))
    settings = Settings(
        openai_api_key="validation-placeholder",
        session_dir=tmp_path / "sessions",
        memory_path=tmp_path / "memory.sqlite",
        checkpoint_path=tmp_path / "checkpoint.sqlite",
        memory_extraction_enabled=True,
        memory_semantic_enabled=False,
    )

    async def run():
        with open_human_chat_application(settings) as application:
            service = ConversationService(application)
            session = application.create_session()
            stream = await service.start_turn(session.id, "question")
            events = service.iter_events(stream)
            item, = await _items(events)
            assert item["kind"] == "tool"
            assert await service.cancel_turn(stream.turn_id) == "cancelling"
            assert [e.type async for e in events][-1] == "turn.cancelled"
            assert application.recover_session_review(session) is None
            assert application._memory_worker.jobs.pending_sources() == []
            assert not application._memory.retriever.has_documents()
            assert application.get_session_with_messages(session.id)[1] == []
            fresh_service = ConversationService(application)
            assert await fresh_service.get_session_turn(session.id) is None
            await service.shutdown()

    asyncio.run(run())


def test_step_over_limit_keeps_answer_for_replanning(monkeypatch):
    from human_chat.agent.ask_user import ask_user
    from human_chat.conversation.interactions import UserInputResult

    def ask(key):
        return AIMessage(content="", tool_calls=[{"name": "ask_user", "id": key, "args": {"question": "目标？"}}])

    model = FakeChatModel([ask("first"), ask("over"), AIMessage(content="未完成")], [
        {"outcome": "resolved", "resolved_request": "处理", "execution_mode": "plan_execute"},
        {"steps": [{"instruction": "询问", "success_criteria": "完成", "review_after": False}]},
        {"outcome": "finish"},
    ])
    registry = ToolRegistry([RegisteredTool(ask_user, "builtin", ToolPolicy(requires_confirmation=False))])
    graph = _build_test_graph(monkeypatch, model, registry, settings=Settings(plan_step_tool_call_limit=1))
    asked = []

    def reply(request):
        asked.append(request.tool_call_id)
        return UserInputResult("respond", "甲目录")

    state = graph.invoke({"question": "处理"}, context={**_graph_context(), "request_user_input": reply})
    assert asked == ["first"] and state["step_history"][0].result.status == "failed"
    payload = json.loads(model.structured_calls[-1][1][-1].content)
    assert payload["user_interactions"] == [{"question": "目标？", "answer": "甲目录"}]


def test_answer_does_not_authorize_write_and_stop_clears_it(monkeypatch, tmp_path):
    def call(key, name, **args):
        return AIMessage(content="", tool_calls=[{"name": name, "id": key, "args": args}])

    model = FakeChatModel([
        call("ask", "ask_user", question="文件名？"),
        call("submit", "StepResultSubmission", status="completed", result="已取得"),
        call("save", "write", path="target.txt", purpose="保存", content="hello"),
    ], [
        {"outcome": "resolved", "resolved_request": "确认后写入", "execution_mode": "plan_execute"},
        {"steps": [{"instruction": action, "success_criteria": "完成", "review_after": False}
                   for action in ("询问文件名", "写入")]},
        {"outcome": "continue"},
    ])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda _: model)

    async def run():
        with open_human_chat_application(isolated_settings(tmp_path)) as app:
            service = ConversationService(app)
            session = app.create_session()
            target = workspace_path(session.id) / "target.txt"
            stream = await service.start_turn(session.id, "确认后写入")
            events = service.iter_events(stream)
            item, = await _items(events)
            _decide(service, stream, item, "respond", message=target.name)
            approval, = await _items(events)
            assert approval["title"] == "确认执行 write" and not target.exists()
            assert app._read_session_snapshot(session).values["user_interactions"] == [
                {"question": "文件名？", "answer": target.name}
            ]
            await service.cancel_turn(stream.turn_id)
            assert [e.type async for e in events][-1] == "turn.cancelled"
            assert not target.exists()
            assert app._read_session_snapshot(session).values["user_interactions"] == []
            await service.shutdown()

    asyncio.run(run())


def test_successive_item_reviews_and_ephemeral_bilingual_reply(monkeypatch, tmp_path):
    calls = []

    @tool
    def record(value: str) -> str:
        """Record an approved test value."""
        calls.append(value)
        return value

    def batch(*values):
        return AIMessage(content="", tool_calls=[
            {"name": "record", "args": {"value": v}, "id": v, "type": "tool_call"}
            for v in values
        ])

    model = FakeChatModel([batch("first", "second"), batch("third"), AIMessage(content="完成"),
                           AIMessage(content="完了しました")])
    character = Character(id="fixture", name="test", system_prompt="test", reply_language="zh",
                          tts=CharacterTtsConfig(ref_audio_path="unused", prompt_text="unused",
                                                 prompt_lang="en", text_lang="ja"))
    registry = ToolRegistry([RegisteredTool(tool=record, source="test", policy=ToolPolicy())])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    monkeypatch.setattr(application_module, "load_character", lambda path: character)
    monkeypatch.setattr(application_module, "open_tool_registry", lambda settings, startup: nullcontext(registry))
    settings = Settings(openai_api_key="test", react_tool_call_limit=4, session_dir=tmp_path / "sessions",
                        checkpoint_path=tmp_path / "checkpoint.sqlite", memory_path=tmp_path / "memory.sqlite",
                        memory_extraction_enabled=False, memory_semantic_enabled=False)

    async def run():
        with open_human_chat_application(settings) as app:
            service = ConversationService(app)
            session = app.create_session()
            stream = await service.start_turn(session.id, "question")
            events = service.iter_events(stream)
            first, second = sorted(await _items(events, 2), key=lambda it: str(it["details"]))
            assert not calls
            with pytest.raises(ReviewDecisionError):
                _decide(service, stream, first, "respond", message="not an approval")
            _decide(service, stream, second, "approve")
            with pytest.raises(ReviewNotPending):
                _decide(service, stream, second, "approve")
            assert await _items(events) == [first]
            _decide(service, stream, first, "reject")
            third, = await _items(events)
            assert third["item_id"] not in {first["item_id"], second["item_id"]}
            assert calls == ["second"]
            with pytest.raises(ReviewNotPending):
                _decide(service, stream, first, "approve")
            _decide(service, stream, third, "reject")
            events = [e async for e in events]
            completion = next(e.data for e in events if e.type == "message.completed")
            assert events[-1].type == "turn.completed"
            assert calls == ["second"]
            assert completion["speech_text"] == "完了しました"
            assert completion["message"]["content"] == "完成"
            assert "speech_text" not in completion["message"]
            assert " ja " in model.calls[-1][0].content
            assert model.calls[-1][-1].content == "完成"
            history = app.get_session_with_messages(session.id)[1]
            assert [m.content for m in history] == ["question", "完成"]
            snapshot = app._read_session_snapshot(session)
            assert "完了しました" not in repr(snapshot.values)
            await service.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("mode,choice", [
    ("plan_execute", "respond"), ("plan_execute", "decline"), ("react", "respond"), ("react", "decline"),
])
def test_ask_user_resumes_same_executor_once(monkeypatch, tmp_path, mode, choice):
    planned = mode == "plan_execute"
    ending = "已使用你提供的名称完成处理。" if choice == "respond" else "未取得名称，已停止。"
    planned_step = {
        "instruction": "取得用户提供的名称并完成处理",
        "success_criteria": "结果包含用户提供的名称",
        "review_after": True,
    }
    model = FakeChatModel(
        [
            AIMessage(content="", tool_calls=[{
                "name": "ask_user",
                "args": {"question": "请提供要使用的名称。"},
                "id": "ask-name",
                "type": "tool_call",
            }]),
            *([AIMessage(content="", tool_calls=[{
                "name": "StepResultSubmission",
                "args": {"status": "completed" if choice == "respond" else "blocked", "result": ending},
                "id": "ask-result",
                "type": "tool_call",
            }])] if planned else []),
            AIMessage(content=ending),
        ],
        structured_responses=[
            {
                "outcome": "resolved",
                "resolved_request": "获取名称后完成处理。",
                "execution_mode": mode,
            },
            *([{"steps": [planned_step]}] if planned else []),
            *([{"outcome": "finish"}] if planned and choice == "respond" else []),
        ],
    )
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    settings = Settings(
        openai_api_key="validation-placeholder",
        session_dir=tmp_path / "sessions",
        memory_path=tmp_path / "memory.sqlite",
        checkpoint_path=tmp_path / "checkpoint.sqlite",
        memory_extraction_enabled=False,
        memory_semantic_enabled=False,
    )

    async def run():
        with open_human_chat_application(settings) as application:
            service = ConversationService(application)
            session = application.create_session()
            stream = await service.start_turn(session.id, "获取名称后处理")
            events = service.iter_events(stream)
            item, = await _items(events)
            assert item["kind"] == "user_input" and item["question"] == "请提供要使用的名称。"
            _decide(service, stream, item, choice, **({"message": "HumanChat"} if choice == "respond" else {}))
            assert [event.type async for event in events][-1] == "turn.completed"
            snapshot = application._read_session_snapshot(session)
            feedback = model.calls[1][-1]
            assert feedback.tool_call_id == "ask-name"
            assert feedback.status == "success"
            assert feedback.content == ("HumanChat" if choice == "respond" else "用户拒绝回答本次提问。")
            assert snapshot.values["user_interactions"] == (
                [{"question": "请提供要使用的名称。", "answer": "HumanChat"}] if planned and choice == "respond" else []
            )
            if planned:
                assert len(snapshot.values["step_history"]) == 1
                assert snapshot.values["plan_end_reason"] == ("planner_finished" if choice == "respond" else "blocked")
            assert application.get_session_with_messages(session.id)[1][-1].content == ending
            await service.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("decision", ["continue", "revise"])
@pytest.mark.parametrize("answer", ["甲目录", "乙目录"])
def test_only_explicit_answers_flow_to_replan_and_future_steps(monkeypatch, decision, answer):
    from human_chat.agent.ask_user import ask_user
    from human_chat.conversation.interactions import UserInputResult

    def done(key):
        return AIMessage(content="", tool_calls=[{"name": "StepResultSubmission", "id": key,
                         "args": {"status": "completed", "result": "已处理"}}])

    planned = {"instruction": "确认目标", "success_criteria": "有答案", "review_after": False}
    later = {**planned, "instruction": "继续执行"}
    revised = {**later, "instruction": "调整后执行"}
    choices = {"a": "respond", "b": "decline", "c": "timeout", "d": "respond"}
    ask = AIMessage(content="", tool_calls=[
        {"name": "ask_user", "id": key, "args": {"question": "目标目录？"}} for key in choices
    ])
    model = FakeChatModel([ask, done("s1"), done("s2"), AIMessage(content="完成"), AIMessage(content="新回复")], [
        {"outcome": "resolved", "resolved_request": "处理", "execution_mode": "plan_execute"},
        {"steps": [planned, later]},
        {"outcome": decision, **({"remaining_steps": [revised]} if decision == "revise" else {})},
    ])
    registry = ToolRegistry([RegisteredTool(ask_user, "builtin", ToolPolicy(requires_confirmation=False))])
    graph = _build_test_graph(monkeypatch, model, registry, settings=Settings(plan_step_tool_call_limit=4))
    context = _graph_context()

    def reply(request):
        choice = choices[request.tool_call_id]
        return UserInputResult(choice, answer if choice == "respond" else None)

    context["request_user_input"] = reply
    state = graph.invoke({"question": "继续"}, context=context)
    expected = [{"question": "目标目录？", "answer": answer}] * 2
    assert state["user_interactions"] == expected
    initial, replan = [json.loads(msgs[-1].content) for schema, msgs in model.structured_calls
                       if schema in (ExecutionPlan, ReplanDecision)]
    assert "user_interactions" not in initial
    assert replan["user_interactions"] == expected
    second = json.loads(model.calls[2][-1].content)
    assert second["user_interactions"] == expected
    assert second["current_step"] == (revised if decision == "revise" else later)
    assert "user_interactions" not in json.loads(model.calls[3][-1].content)
    assert answer not in str(state["messages"])
    next_state = graph.invoke({**state, "question": "新回合", "input_source": None}, context=context)
    assert next_state["user_interactions"] == []
    assert answer not in str(model.calls[-1])


def test_failed_model_turn_releases_session_for_retry(monkeypatch, tmp_path):
    class FailOnceModel(FakeChatModel):
        def invoke(self, messages):
            if not self.calls:
                self.calls.append(list(messages))
                raise RuntimeError("isolated provider failure")
            return super().invoke(messages)

    model = FailOnceModel([AIMessage(content="recovered reply")])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    settings = Settings(
        openai_api_key="validation-placeholder",
        memory_extraction_enabled=False,
        memory_semantic_enabled=False,
        session_dir=tmp_path / "sessions",
        memory_path=tmp_path / "memory.sqlite",
        checkpoint_path=tmp_path / "checkpoint.sqlite",
    )

    async def run():
        with open_human_chat_application(settings) as application:
            service = ConversationService(application)
            session = application.create_session()
            stream = await service.start_turn(session.id, "failing question")
            events = [event async for event in service.iter_events(stream)]
            assert events[-1].type == "turn.failed"
            assert "isolated provider failure" not in events[-1].data["message"]
            assert await service.get_session_turn(session.id) is None

            retry = await service.start_turn(session.id, "retry question")
            events = [event async for event in service.iter_events(retry)]
            assert events[-1].type == "turn.completed"
            assert application.get_session_with_messages(session.id)[1][-1].content == "recovered reply"
            await service.shutdown()

    asyncio.run(run())
