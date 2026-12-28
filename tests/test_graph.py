import asyncio
import json
import time
from contextlib import nullcontext
from threading import Barrier, Event
from types import SimpleNamespace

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
from human_chat.conversation.models import (
    ItemizedReviewRequest, PendingToolCall, ReviewDecisionError, ReviewDecisionRequest, ToolReview, UserInputReview,
)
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
from human_chat.agent.plan_execute.models import ExecutionPlan, InitialPlanningResult, ReplanDecision
from human_chat.agent.request_understanding import MemoryTriageDecision, TriageDecision
from human_chat.session_workspace import workspace_path
from human_chat.tool_registry import RegisteredTool, ToolPolicy, ToolRegistry
from human_chat.tool_search import ToolSearch
from tests.application_settings import isolated_settings
from tests.model_fakes import AssessmentModel, FakeChatModel, discover, stub_embeddings
from tests.memory_fixtures import operation


@tool("lookup_context")
def lookup_context(value: str) -> str:
    """Return test project context."""
    return f"context:{value}"


def _build_test_graph(
    monkeypatch,
    model,
    registry=None,
    context_builder=None,
    memory_retriever=None,
    settings=None,
    character=None,
    embeddings=None,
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
        tool_search=ToolSearch(registry, embeddings or SimpleNamespace(embed_documents=lambda texts: [[1.0]] * len(texts))),
        character=character or Character(id="fixture", name="Fixture", system_prompt="Test.", reply_language="zh"),
    )


def test_direct_reply_reuses_first_model_response(monkeypatch):
    model = FakeChatModel([AIMessage(content="直接回答")])
    app = _build_test_graph(monkeypatch, model)

    result = app.invoke({"question": "你好"})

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
            {"name": name, "id": i, "args": {"path": "README.md"} if name == "read_project_file"
             else {"value": i}} for i in ids])

    class Model(FakeChatModel):
        def invoke(self, messages, config=None, **kwargs):
            if len(self.calls) == 2:
                assert "HumanChat" in messages[-1].content
                assert "docs_write" not in self.visible_tools[-1]
                release.set()
                assert published.wait(5)
            return super().invoke(messages, config, **kwargs)

    step = {"instruction": "write", "success_criteria": "written", "review_after": True,
            "suggested_tool_names": ["docs_write"]}
    done = AIMessage(content="", tool_calls=[{"name": "StepResultSubmission", "id": "done",
                      "args": {"status": "completed", "result": "fixture"}}])
    model = Model([discover("read"), calls("read_project_file", "readme"), discover("write", "search2"),
                   calls("docs_write", "A", "B"), calls("docs_write", "C"), AIMessage(content="end"),
                   calls("docs_write", "step-write"), done, AIMessage(content="summary")],
                  [{"outcome": "resolved", "execution_mode": mode, "resolved_request": mode}
                   for mode in ("react", "plan_execute")] +
                  [{"queries": ["write"]}, {"steps": [step]}, {"outcome": "finish"}])
    embeddings = SimpleNamespace(embed_documents=lambda texts: [
        [1, 0] if t == "write" or t.startswith("docs_write:") else [0, 1] for t in texts])
    monkeypatch.setattr(application_module, "create_embeddings", lambda s: embeddings)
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
    settings = Settings(openai_api_key="test", react_tool_call_limit=4, mcp_enabled=True, mcp_config_path=config,
                        session_dir=tmp_path/"sessions", memory_path=tmp_path/"memory.sqlite",
                        checkpoint_path=tmp_path/"checkpoint.sqlite", memory_extraction_enabled=False,
                        memory_semantic_enabled=False)

    async def run():
        with open_human_chat_application(settings) as app:
            service = ConversationService(app)
            session = app.create_session()
            for mode in ("react", "plan"):
                stream = await service.start_turn(session.id, mode)
                events = [e async for e in service.iter_events(stream)]
                assert events[-1].type == "review.required"
                assert executed == (["A"] if mode == "plan" and choice == "approve" else [])
                items = events[-1].data["items"]
                assert [(i["title"], i["details"]["value"]) for i in items] == [
                    ("docs_write", "A" if mode == "react" else "step-write")]
                stream = await service.resume_turn(stream.turn_id, decision=ReviewDecisionRequest(decision=choice))
                events = [e async for e in service.iter_events(stream)]
                assert events[-1].type == "turn.completed"
            assert executed == (["A", "step-write"] if choice == "approve" else [])
            results = {m.tool_call_id: m for m in model.calls[5] if isinstance(m, ToolMessage)}
            assert results["B"].status == results["C"].status == "error"
            assert "docs_write" in model.visible_tools[6]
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
    events = list(graph.stream({"question": "问题"}, stream_mode=["values", "custom"]))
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
    events = list(graph.stream({"question": "问题"}, stream_mode=["custom"]))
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

    result = app.invoke({"question": "继续"})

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

    result = app.invoke({"question": "继续上次的 HumanChat 项目"})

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

    result = app.invoke({"question": "把它发给他"})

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
        app.invoke({"question": "无法理解的请求"})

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
    model = FakeChatModel([discover(), tool_call, AIMessage(content="基于工具结果回答")])
    registry = ToolRegistry(
        [RegisteredTool(tool=lookup_context, source="test", policy=ToolPolicy(requires_confirmation=False))]
    )
    app = _build_test_graph(monkeypatch, model, registry)

    result = app.invoke({"question": "查看项目"})

    assert result["assistant_text"] == "基于工具结果回答"
    assert len(model.calls) == 3
    assert model.calls[-1][-1].content == "context:graph"
    assert model.visible_tools[0] == ["search_tools", "ask_user"]
    assert "lookup_context" in model.visible_tools[1]
    assert "tool_messages" not in result
    assert not any(isinstance(message, ToolMessage) for message in result["messages"])
    assert len(model.structured_calls) == 1


def test_parallel_searches_merge_visible_names_and_keep_errors_paired(monkeypatch):
    @tool
    def other() -> str:
        """Other action."""
        return "other"

    def embed(texts):
        vectors = {"read": [1, 0], "other": [0, 1], "bad": []}
        return [vectors[t] if t in vectors else ([1, 0] if t.startswith("lookup_context:") else [0, 1])
                for t in texts]

    batch = AIMessage(content="", tool_calls=[discover(q, q).tool_calls[0] for q in ("read", "other", "bad")])
    model = FakeChatModel([batch, AIMessage(content="ok")])
    app = _build_test_graph(monkeypatch, model, ToolRegistry([RegisteredTool(t, "test", ToolPolicy(requires_confirmation=False)) for t in (lookup_context, other)]),
                            embeddings=SimpleNamespace(embed_documents=embed))
    app.invoke({"question": "test"})
    assert set(model.visible_tools[1]) == {"search_tools", "ask_user", "lookup_context", "other"}
    assert {m.tool_call_id: m.status for m in model.calls[1] if isinstance(m, ToolMessage)} == {
        "read": "success", "other": "success", "bad": "error"}


def test_guess_of_protected_name_neither_interrupts_nor_executes(monkeypatch):
    call = AIMessage(content="", tool_calls=[{"name": "lookup_context", "args": {"value": "x"}, "id": "guess"}])
    model = FakeChatModel([call, AIMessage(content="unavailable")])
    registry = ToolRegistry([RegisteredTool(lookup_context, "test", ToolPolicy())])
    result = _build_test_graph(monkeypatch, model, registry).invoke({"question": "test"})
    assert result["assistant_text"] == "unavailable"
    error = model.calls[-1][-1]
    assert error.tool_call_id == "guess" and error.status == "error" and "未加载" in error.content


def test_loaded_tool_results_checked_before_next_model_request(monkeypatch):
    from human_chat.context.budget import RequestBudgetError

    @tool
    def large() -> str:
        """Return a large fixture."""
        return " oversized" * 10000

    model = FakeChatModel([discover(), AIMessage(content="", tool_calls=[{"name": "large", "id": "big", "args": {}}])])
    app = _build_test_graph(monkeypatch, model, ToolRegistry([RegisteredTool(large, "test", ToolPolicy(requires_confirmation=False))]),
                            settings=Settings(chat_context_tokens=4000, chat_output_tokens=1000))
    with pytest.raises(RequestBudgetError, match="input budget"):
        app.invoke({"question": "read"})
    assert len(model.calls) == 2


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

    result = app.invoke({"question": "连续查询项目"})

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
        "suggested_tool_names": ["unverified"],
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

    result = app.invoke({"question": "读取配置并整理"})

    assert result["assistant_text"] == "计划中的两个步骤已完成。"
    assert "屏幕回复必须使用 zh" in model.calls[-1][0].content
    assert "用 zh 撰写问题" in model.calls[0][0].content
    assert result["plan_end_reason"] == "completed"
    assert len(result["step_history"]) == 2
    assert result["step_history"][0].step.suggested_tool_names == []
    assert result["remaining_steps"] == []
    assert [record.result.result for record in result["step_history"]] == [
        "配置为 sqlite。",
        "已整理配置摘要。",
    ]
    assert len(model.calls) == 3
    assert len(model.structured_calls) == 2
    assert "tool_capabilities" not in json.loads(next(msgs for schema, msgs in model.structured_calls if schema is InitialPlanningResult)[-1].content)
    assert not any(isinstance(message, ToolMessage) for message in model.calls[1])
    assert [message.content for message in result["messages"]] == [
        "读取配置并整理",
        "计划中的两个步骤已完成。",
    ]


@pytest.mark.parametrize("outcome", ["continue", "revise"])
def test_capability_queries_filter_hints_and_replan_scope(monkeypatch, outcome):
    step = {"instruction": "查看上下文", "success_criteria": "得到内容", "review_after": True,
            "suggested_tool_names": ["invented", "lookup_context"]}
    last = {**step, "review_after": False}
    def done(i):
        return AIMessage(content="", tool_calls=[{"name": "StepResultSubmission", "id": i,
                         "args": {"status": "completed", "result": "得到内容"}}])
    model = FakeChatModel([done("a"), done("b"), AIMessage(content="完成")], [
        {"outcome": "resolved", "resolved_request": "读取", "execution_mode": "plan_execute"},
        {"queries": ["读取", "查找"]}, {"steps": [step, last]},
        {"outcome": outcome, **({"remaining_steps": [last]} if outcome == "revise" else {})},
    ])
    app = _build_test_graph(monkeypatch, model, ToolRegistry([RegisteredTool(lookup_context, "test", ToolPolicy(requires_confirmation=False))]))
    result = app.invoke({"question": "读取"})
    searches = json.loads(next(msgs for schema, msgs in model.structured_calls if schema is ExecutionPlan)[-1].content)["capability_results"]
    assert [s["query"] for s in searches] == ["读取", "查找"]
    assert len(model.structured_calls) == 4
    # Inspect the actual planner, step and replanner inputs, not just graph state.
    for messages in [*(msgs for schema, msgs in model.structured_calls if schema is not TriageDecision), *model.calls[:-1]]:
        records = json.loads(messages[-1].content)["memory_context"]
        assert len(records) == 1
        assert "用户希望理解修改原因" in records[0]["text"]
        assert (records[0]["status"], records[0]["purpose"]) == ("current", "guidance")
    assert "用户希望理解修改原因" not in json.dumps(result["memory_context"], ensure_ascii=False)
    assert [r.step.suggested_tool_names for r in result["step_history"]] == [
        ["lookup_context"], ["lookup_context"] if outcome == "continue" else []]


def test_enlarged_planning_payload_fails_before_second_llm_call(monkeypatch):
    from human_chat.context.budget import RequestBudgetError

    model = FakeChatModel([], [
        {"outcome": "resolved", "resolved_request": "test", "execution_mode": "plan_execute"},
        {"queries": ["specific capability " * 4000]},
    ])
    app = _build_test_graph(monkeypatch, model, settings=Settings(chat_context_tokens=5000, chat_output_tokens=1000))
    with pytest.raises(RequestBudgetError, match="input budget"):
        app.invoke({"question": "test"})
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

    result = app.invoke({"question": "检查状态后决定"})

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

    result = app.invoke({"question": "完成任务"})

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

    result = app.invoke({"question": "完成外部任务"})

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

    result = app.invoke({"question": "查询多项上下文"})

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

    result = app.invoke({"question": "执行受限任务"})

    assert result["plan_end_reason"] == "hard_limit"
    assert len(result["step_history"]) == 1


def test_review_decisions_map_to_their_own_resume_protocol():
    tool_review = ToolReview(tuple(
        PendingToolCall(call_id, "lookup", "local", {}) for call_id in ("first", "second")
    ))
    user_input = UserInputReview("请补充")
    with pytest.raises(ReviewDecisionError):
        ConversationService._resume_value(user_input, ItemizedReviewRequest(
            items=[{"id": "first", "decision": "approve"}]), {})
    assert ConversationService._resume_value(
        tool_review,
        ReviewDecisionRequest(decision="approve"),
        {"first": "ready", "second": "ready"},
    ) == {"decisions": [{"type": "approve"}, {"type": "approve"}]}
    assert ConversationService._resume_value(
        user_input,
        ReviewDecisionRequest(decision="respond", message="补充内容"),
        {},
    ) == {"decisions": [{"type": "respond", "message": "补充内容"}]}
    assert ConversationService._resume_value(
        user_input,
        ReviewDecisionRequest(decision="stop"),
        {},
    ) == {
        "decisions": [{
            "type": "reject",
            "message": "用户选择不提供该信息并停止当前步骤。",
        }]
    }
    with pytest.raises(ReviewDecisionError):
        ConversationService._resume_value(
            tool_review,
            ReviewDecisionRequest(decision="respond", message="不适用"),
            {},
        )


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
        stream = app.stream_turn(session.id, "question", control=RunControl())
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
    stub_embeddings(monkeypatch)
    monkeypatch.setattr(application_module, "open_tool_registry", lambda _: nullcontext(registry))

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
    model = Model([discover(), *(probe(mode, stage) for mode in modes for stage in ("start", "resume")),
                   AIMessage(content="done"), AIMessage(content="done")],
                  [{"outcome": "resolved", "execution_mode": mode, "resolved_request": mode} for mode in modes]
                  + [{"queries": ["workspace"]}, {"steps": [{"instruction": "inspect", "success_criteria": "recorded",
                       "review_after": False, "suggested_tool_names": ["inspect_workspace", "protected"]}]}])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda _: model)
    character = Character(id="test", name="test", system_prompt="test", reply_language="zh")

    async def run():
        with open_human_chat_application(isolated_settings(tmp_path), character=character) as app:
            service = ConversationService(app)
            sessions = {mode: app.create_session() for mode in modes}
            turn_ids = []
            for mode, session in sessions.items():
                stream = await service.start_turn(session.id, mode)
                events = [event async for event in service.iter_events(stream)]
                assert events[-1].type == "review.required"
                assert seen[f"{mode}-start"] == workspace_path(session.id)
                turn_ids.append(stream.turn_id)

            async def approve(turn_id):
                stream = await service.resume_turn(turn_id, decision=ReviewDecisionRequest(decision="approve"))
                events = [event async for event in service.iter_events(stream)]
                assert events[-1].type == "turn.completed"

            await asyncio.gather(*(approve(turn_id) for turn_id in turn_ids))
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
                           discover(), AIMessage(content="", tool_calls=[{"name": "record", "id": "a", "args": {}}]),
                           AIMessage(content="repaired")])
    stub_embeddings(monkeypatch)
    monkeypatch.setattr(graph_module, "create_chat_model", lambda _: model)
    monkeypatch.setattr(MemoryFormation, "prepare", lambda *_: FormationPlan(operations=[]))
    registry = ToolRegistry([RegisteredTool(record, "test")])
    monkeypatch.setattr(application_module, "open_tool_registry", lambda _: nullcontext(registry))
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
            pending = (await send(a, "record"))[-1]
            assert pending.type == "review.required" and app._memory_worker.jobs.pending_sources()
            directory.rename(moved)
            turn_id = pending.data["turn_id"]
            stream = await service.resume_turn(turn_id, decision=ReviewDecisionRequest(decision="approve"))
            events = [event async for event in service.iter_events(stream)]
            assert [e.type for e in events] == ["turn.resumed", "turn.failed"]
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

    stub_embeddings(monkeypatch)
    settings = isolated_settings(tmp_path)
    model = FakeChatModel([AIMessage(content="first answer"), AIMessage(content="new answer")])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    character = Character(id="test", name="test", system_prompt="test", reply_language="zh")
    with open_human_chat_application(settings, character=character) as before:
        session = before.create_session()
        list(before.stream_turn(session.id, "first", control=RunControl()))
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
    stub_embeddings(monkeypatch)
    monkeypatch.setattr(
        graph_module, "create_chat_model",
        lambda settings: FakeChatModel([discover(), AIMessage(content="", tool_calls=[
            {"name": "lookup_context", "args": {"value": "test"}, "id": "protected-1", "type": "tool_call"}])]),
    )
    registry = ToolRegistry([RegisteredTool(tool=lookup_context, source="test", policy=ToolPolicy())])
    monkeypatch.setattr(application_module, "open_tool_registry", lambda settings: nullcontext(registry))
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
            events = [event async for event in service.iter_events(stream)]
            assert events[-1].type == "review.required" and events[-1].data["kind"] == "tool"
            assert await service.cancel_turn(stream.turn_id) == "cancelled"
            assert application.recover_session_review(session) is None
            assert application._memory_worker.jobs.pending_sources() == []
            assert not application._memory.retriever.has_documents()
            assert application.get_session_with_messages(session.id)[1] == []
            fresh_service = ConversationService(application)
            assert await fresh_service.get_session_turn(session.id) is None
            await service.shutdown()

    asyncio.run(run())


def test_project_tools_exclude_active_environment_file(monkeypatch, tmp_path):
    from human_chat.local_tools import project_files

    root = tmp_path / "project"
    root.mkdir()
    active = root / "active.env"
    active.write_text("needle=private-sentinel", encoding="utf-8")
    (root / "notes.txt").write_text("needle=public", encoding="utf-8")
    monkeypatch.setattr(project_files, "PROJECT_ROOT", root)
    settings = isolated_settings(tmp_path)
    settings._dotenv_path = active
    settings.react_tool_call_limit = 4  # Tool discovery plus the three project file tools.
    stub_embeddings(monkeypatch)
    calls = AIMessage(content="", tool_calls=[
        {"id": "read", "name": "read_project_file", "args": {"path": "active.env"}},
        {"id": "search", "name": "search_project_text", "args": {"query": "needle"}},
        {"id": "list", "name": "list_project_files", "args": {}},
    ])
    model = FakeChatModel([discover(), calls, AIMessage(content="done")])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda _: model)
    character = Character(id="test", name="test", system_prompt="test", reply_language="zh")
    with open_human_chat_application(settings, character=character) as app:
        session = app.create_session()
        list(app.stream_turn(session.id, "project", control=RunControl()))
    results = {m.tool_call_id: m.content for m in model.calls[-1] if isinstance(m, ToolMessage)}
    assert "private-sentinel" not in results["read"] and "不允许" in results["read"]
    assert results["search"] == "notes.txt:1: needle=public"
    assert results["list"] == "notes.txt"


@pytest.mark.parametrize(
    ("decision", "expected_calls"),
    [("approve", 1), ("reject", 0)],
)
def test_protected_tool_uses_official_review_resume_protocol(
    monkeypatch,
    tmp_path,
    decision,
    expected_calls,
):
    calls = []
    stub_embeddings(monkeypatch)

    @tool("protected_lookup")
    def protected_lookup(value: str) -> str:
        """Return protected test context."""

        calls.append(value)
        return f"protected:{value}"

    model = FakeChatModel([discover(),
        AIMessage(content="", tool_calls=[{
            "name": "protected_lookup",
            "args": {"value": "test"},
            "id": f"protected-{decision}",
            "type": "tool_call",
        }]),
        AIMessage(content=f"{decision} reply"),
    ])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    registry = ToolRegistry([
        RegisteredTool(
            tool=protected_lookup,
            source="test",
            policy=ToolPolicy(),
        )
    ])
    monkeypatch.setattr(
        application_module,
        "open_tool_registry",
        lambda settings: nullcontext(registry),
    )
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
            stream = await service.start_turn(session.id, "question")
            events = [event async for event in service.iter_events(stream)]
            review = next(event for event in events if event.type == "review.required")
            assert review.data["kind"] == "tool"
            assert review.data["items"][0]["title"] == "protected_lookup"

            resumed = await service.resume_turn(
                stream.turn_id,
                decision=ReviewDecisionRequest(decision=decision),
            )
            resumed_events = [
                event async for event in service.iter_events(resumed)
            ]
            assert resumed_events[-1].type == "turn.completed"
            assert application.get_session_with_messages(session.id)[1][-1].content == (
                f"{decision} reply"
            )
            assert len(calls) == expected_calls
            await service.shutdown()

    asyncio.run(run())


def test_successive_item_reviews_and_ephemeral_bilingual_reply(monkeypatch, tmp_path):
    calls = []
    stub_embeddings(monkeypatch)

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

    model = FakeChatModel([discover(), batch("first", "second"), batch("third"), AIMessage(content="完成"),
                           AIMessage(content="完了しました")])
    character = Character(id="fixture", name="test", system_prompt="test", reply_language="zh",
                          tts=CharacterTtsConfig(ref_audio_path="unused", prompt_text="unused",
                                                 prompt_lang="en", text_lang="ja"))
    registry = ToolRegistry([RegisteredTool(tool=record, source="test", policy=ToolPolicy())])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda settings: model)
    monkeypatch.setattr(application_module, "load_character", lambda path: character)
    monkeypatch.setattr(application_module, "open_tool_registry", lambda settings: nullcontext(registry))
    settings = Settings(openai_api_key="test", react_tool_call_limit=4, session_dir=tmp_path / "sessions",
                        checkpoint_path=tmp_path / "checkpoint.sqlite", memory_path=tmp_path / "memory.sqlite",
                        memory_extraction_enabled=False, memory_semantic_enabled=False)

    async def run():
        with open_human_chat_application(settings) as app:
            service = ConversationService(app)
            session = app.create_session()
            stream = await service.start_turn(session.id, "question")
            events = [e async for e in service.iter_events(stream)]
            first, second = [it["id"] for it in events[-1].data["items"]]
            recovered = await ConversationService(app).get_session_turn(session.id)
            assert [it["id"] for it in recovered.review["items"]] == [first, second]
            for ids in ([first], [first, first], [first, "unknown"], [first, second, "extra"]):
                with pytest.raises(ReviewDecisionError):
                    await service.resume_turn(stream.turn_id, decision=ItemizedReviewRequest(
                        items=[{"id": item, "decision": "approve"} for item in ids]))
            assert not calls
            resumed = await service.resume_turn(stream.turn_id, decision=ItemizedReviewRequest(items=[
                {"id": second, "decision": "approve"}, {"id": first, "decision": "reject"}]))
            events = [e async for e in service.iter_events(resumed)]
            third = events[-1].data["items"][0]["id"]
            assert third not in (first, second)
            assert calls == ["second"]
            with pytest.raises(ReviewDecisionError):
                await service.resume_turn(stream.turn_id, decision=ItemizedReviewRequest(
                    items=[{"id": first, "decision": "approve"}]))
            resumed = await service.resume_turn(stream.turn_id, decision=ItemizedReviewRequest(
                items=[{"id": third, "decision": "reject"}]))
            events = [e async for e in service.iter_events(resumed)]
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


@pytest.mark.parametrize("mode", ["react", "plan_execute"])
def test_discovery_limit_survives_approval_but_resets_for_next_scope(monkeypatch, tmp_path, mode):
    executed = []

    @tool
    def record(value: str) -> str:
        """Record a test value."""
        executed.append(value)
        return value

    def batch(*ids):
        return AIMessage(content="", tool_calls=[{"name": "record", "args": {"value": i}, "id": i} for i in ids])

    step = {"instruction": "record", "success_criteria": "recorded", "review_after": False}
    react = mode == "react"
    decision = {"outcome": "resolved", "resolved_request": "test", "execution_mode": mode}
    planned = [decision, {"queries": ["record"]}, {"steps": [
        {**step, "suggested_tool_names": ["record"]}, step]}, {"outcome": "continue"}]
    done = AIMessage(content="", tool_calls=[{"name": "StepResultSubmission", "id": "done",
                     "args": {"status": "completed", "result": "found"}}])
    model = FakeChatModel(
        [discover(), batch("A", "B"), batch("C"), AIMessage(content="end"),
         discover(call_id="s2"), batch("D"), AIMessage(content="end2")] if react else
        [batch("A"), batch("B"), discover(), done, AIMessage(content="summary")],
        [decision, decision] if react else planned)
    stub_embeddings(monkeypatch)
    registry = ToolRegistry([RegisteredTool(record, "test", ToolPolicy())])
    monkeypatch.setattr(graph_module, "create_chat_model", lambda s: model)
    monkeypatch.setattr(application_module, "open_tool_registry", lambda s: nullcontext(registry))
    monkeypatch.setattr(application_module, "load_character", lambda path: Character(
        id="test", name="test", system_prompt="test", reply_language="zh"))
    settings = Settings(openai_api_key="test", react_tool_call_limit=2, plan_step_tool_call_limit=1,
                        session_dir=tmp_path/"sessions", memory_path=tmp_path/"memory.sqlite",
                        checkpoint_path=tmp_path/"checkpoint.sqlite", memory_extraction_enabled=False,
                        memory_semantic_enabled=False)

    async def run():
        with open_human_chat_application(settings) as app:
            service = ConversationService(app)
            session = app.create_session()
            for turn in range(2 if react else 1):
                stream = await service.start_turn(session.id, "test")
                events = [e async for e in service.iter_events(stream)]
                assert events[-1].type == "review.required"
                assert len(events[-1].data["items"]) == 1
                stream = await service.resume_turn(stream.turn_id, decision=ReviewDecisionRequest(decision="approve"))
                events = [e async for e in service.iter_events(stream)]
                assert events[-1].type == "turn.completed"
            if react:
                assert executed == ["A", "D"]
                assert {m.tool_call_id: m.status for m in model.calls[3] if isinstance(m, ToolMessage)} == {
                    "discover": "success", "A": "success", "B": "error", "C": "error"}
                assert "record" not in model.visible_tools[4]
            else:
                assert executed == ["A"]
                snapshot = app._read_session_snapshot(session)
                assert [r["result"]["status"] if isinstance(r, dict) else r.result.status
                        for r in snapshot.values["step_history"]] == ["failed", "completed"]
                assert "record" in model.visible_tools[0] and "record" not in model.visible_tools[2]
                assert "record" in model.visible_tools[3]
            await service.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("mode,choice", [
    ("plan_execute", "respond"), ("plan_execute", "stop"), ("react", "respond"), ("react", "stop"),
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
            events = [event async for event in service.iter_events(stream)]
            review = next(event for event in events if event.type == "review.required")
            assert review.data == {
                "turn_id": stream.turn_id,
                "kind": "user_input",
                "question": "请提供要使用的名称。",
            }

            resumed = await service.resume_turn(
                stream.turn_id,
                decision=ReviewDecisionRequest(
                    decision=choice,
                    message="HumanChat" if choice == "respond" else None,
                ),
            )
            resumed_events = [
                event async for event in service.iter_events(resumed)
            ]
            assert resumed_events[-1].type == "turn.completed"
            snapshot = application._read_session_snapshot(session)
            feedback = model.calls[1][-1]
            assert feedback.tool_call_id == "ask-name"
            assert feedback.status == ("success" if choice == "respond" else "error")
            if planned:
                assert len(snapshot.values["step_history"]) == 1
                assert snapshot.values["plan_end_reason"] == ("planner_finished" if choice == "respond" else "blocked")
            assert application.get_session_with_messages(session.id)[1][-1].content == ending
            await service.shutdown()

    asyncio.run(run())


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
