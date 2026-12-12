"""Compose the turn graph without exposing either executor's private messages."""

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from human_chat.agent.plan_execute.executor import build_step_node
from human_chat.agent.plan_execute.planner import Planner
from human_chat.agent.react.executor import build_react_node
from human_chat.agent.request_understanding import invoke_request_understanding
from human_chat.agent.state import ChatState
from human_chat.assistant.reply import persona_prompt, screen_instruction
from human_chat.assistant.speech import build_speech_script
from human_chat.character import Character
from human_chat.config import Settings
from human_chat.context.history import select_recent_turns
from human_chat.llm import create_chat_model
from human_chat.logging_config import get_logger
from human_chat.memory.references import context_references
from human_chat.memory.retrieval import MemoryRetriever
from human_chat.memory.service import MemoryService
from human_chat.messages import SourceMessage, message_text, new_source
from human_chat.tool_discovery import make_search_tool
from human_chat.tool_registry import ToolRegistry
from human_chat.tool_review import ask_user
from human_chat.tool_search import ToolSearch

logger = get_logger(__name__)


def build_graph(
    settings: Settings,
    *,
    memory_service: MemoryService,
    memory_retriever: MemoryRetriever,
    context_builder,
    checkpointer=None,
    tool_search: ToolSearch,
    tool_registry: ToolRegistry,
    character: Character,
):
    llm = create_chat_model(settings)
    base_tools = [make_search_tool(tool_search), ask_user]
    run_react_agent = build_react_node(
        llm, settings, base_tools, tool_registry, memory_service, persona_prompt(character),
    )
    execute_plan_step = build_step_node(
        llm, settings, base_tools, tool_registry, memory_service, character.reply_language,
    )
    planner = Planner(
        llm=llm,
        settings=settings,
        memory_service=memory_service,
        tool_search=tool_search,
        tool_registry=tool_registry,
        screen_instruction=screen_instruction(character),
    )

    def initialize_turn(state: ChatState, config: RunnableConfig):
        source = SourceMessage.model_validate(state.input_source) if state.input_source else None
        if source is None or source.content != state.question or any(m.id == source.id for m in state.messages):
            source = new_source(state.question, user_id=settings.memory_user_id,
                                session_id=str(config.get("configurable", {}).get("thread_id", "standalone")))
        if source.user_id != settings.memory_user_id or source.role != "user":
            raise ValueError("Input source does not match the configured user")
        # 这些字段属于“当前一轮提问”的临时执行状态。每次新提问都清空审批结果，
        # 防止上一轮对某个工具的批准被错误复用于下一轮调用。
        return {
            "input_source": source.model_dump(mode="json"),
            "resolved_request": "",
            "clarification_question": "",
            "execution_mode": "react",
            "memory_context": {},
            "assistant_text": "",
            "remaining_steps": [],
            "step_history": [],
            "step_used_ask_user": False,
            "plan_end_reason": None,
        }

    def _build_recent_context_payload(state: ChatState) -> list[dict[str, str]]:
        recent = select_recent_turns(state.messages, settings.memory_history_tokens)
        return [
            {"role": message.type, "content": message_text(message)}
            for message in recent
        ]

    def understand_request(state: ChatState):
        result = invoke_request_understanding(
            llm,
            memory_retriever,
            state.question,
            _build_recent_context_payload(state),
            reply_language=character.reply_language,
        )
        return result.model_dump(exclude={"outcome"})

    def build_memory_context(state: ChatState):
        memory_context = context_references(
            context_builder.build(
                state.resolved_request,
                _build_recent_context_payload(state),
            )
        )
        return {"memory_context": memory_context}

    def reply_clarification(state: ChatState):
        return {"assistant_text": state.clarification_question}

    def before_plan_step(
        state: ChatState,
    ) -> Command[Literal[
        "mark_plan_hard_limit",
        "mark_plan_completed",
        "execute_plan_step",
    ]]:
        if len(state.step_history) >= settings.plan_hard_execution_limit:
            return Command(goto="mark_plan_hard_limit")
        if not state.remaining_steps:
            return Command(goto="mark_plan_completed")
        return Command(goto="execute_plan_step")

    def mark_plan_hard_limit(state: ChatState):
        return {"plan_end_reason": "hard_limit"}

    def mark_plan_completed(state: ChatState):
        return {"plan_end_reason": "completed"}

    def route_after_plan_step(state: ChatState):
        latest = state.step_history[-1]
        if latest.result.status == "blocked":
            return "mark_plan_blocked"
        if latest.result.status == "failed":
            return "replan_or_finish"
        if state.step_used_ask_user:
            return "replan_or_finish"
        if latest.step.review_after:
            return "replan_or_finish"
        return "before_plan_step"

    def mark_plan_blocked(state: ChatState):
        return {"plan_end_reason": "blocked"}

    def replan_or_finish(
        state: ChatState,
    ) -> Command[Literal["before_plan_step", "summarize_plan_result"]]:
        decision = planner.replan(state)
        if decision.outcome == "continue":
            return Command(
                update={"step_used_ask_user": False},
                goto="before_plan_step",
            )
        if decision.outcome == "revise":
            return Command(
                update={
                    "remaining_steps": [s.model_copy(update={"suggested_tool_names": []}) for s in decision.remaining_steps],
                    "step_used_ask_user": False,
                },
                goto="before_plan_step",
            )
        return Command(
            update={
                "plan_end_reason": "planner_finished",
                "step_used_ask_user": False,
            },
            goto="summarize_plan_result",
        )

    def finalize_reply(state: ChatState):
        assistant_text = state.assistant_text.strip()
        if not assistant_text:
            raise RuntimeError("模型没有返回可显示的文本回答。")

        speech_text = build_speech_script(assistant_text, character, llm, settings)
        if speech_text:
            get_stream_writer()({"speech_text": speech_text})

        logger.info("Generated assistant reply")
        return {
            "assistant_text": assistant_text,
            "messages": [
                SourceMessage.model_validate(state.input_source).to_message(),
                new_source(assistant_text, user_id=settings.memory_user_id,
                           session_id=state.input_source["session_id"], role="assistant").to_message(),
            ],
        }

    def finish_turn(state: ChatState):
        return {}

    def route_after_request_understanding(state: ChatState):
        if state.clarification_question:
            return "reply_clarification"
        return "build_memory_context"

    def route_execution_mode(state: ChatState):
        if state.execution_mode == "plan_execute":
            return "create_plan"
        return "run_react_agent"

    workflow = StateGraph(ChatState)
    workflow.add_node("initialize_turn", initialize_turn)
    workflow.add_node("understand_request", understand_request)
    workflow.add_node("build_memory_context", build_memory_context)
    workflow.add_node("reply_clarification", reply_clarification)
    workflow.add_node("run_react_agent", run_react_agent)
    workflow.add_node("create_plan", planner.create_plan)
    workflow.add_node("before_plan_step", before_plan_step)
    workflow.add_node("mark_plan_hard_limit", mark_plan_hard_limit)
    workflow.add_node("mark_plan_completed", mark_plan_completed)
    workflow.add_node("execute_plan_step", execute_plan_step)
    workflow.add_node("mark_plan_blocked", mark_plan_blocked)
    workflow.add_node("replan_or_finish", replan_or_finish)
    workflow.add_node("summarize_plan_result", planner.summarize_plan_result)
    workflow.add_node("finalize_reply", finalize_reply)
    workflow.add_node("finish_turn", finish_turn)
    workflow.add_edge(START, "initialize_turn")
    workflow.add_edge("initialize_turn", "understand_request")
    workflow.add_conditional_edges(
        "understand_request",
        route_after_request_understanding,
        {
            "build_memory_context": "build_memory_context",
            "reply_clarification": "reply_clarification",
        },
    )
    workflow.add_conditional_edges(
        "build_memory_context",
        route_execution_mode,
        {
            "run_react_agent": "run_react_agent",
            "create_plan": "create_plan",
        },
    )
    workflow.add_edge("reply_clarification", "finalize_reply")
    workflow.add_edge("run_react_agent", "finalize_reply")
    workflow.add_edge("create_plan", "before_plan_step")
    workflow.add_edge("mark_plan_hard_limit", "summarize_plan_result")
    workflow.add_edge("mark_plan_completed", "summarize_plan_result")
    workflow.add_conditional_edges(
        "execute_plan_step",
        route_after_plan_step,
        {
            "mark_plan_blocked": "mark_plan_blocked",
            "replan_or_finish": "replan_or_finish",
            "before_plan_step": "before_plan_step",
        },
    )
    workflow.add_edge("mark_plan_blocked", "summarize_plan_result")
    workflow.add_edge("summarize_plan_result", "finalize_reply")
    workflow.add_edge("finalize_reply", "finish_turn")
    workflow.add_edge("finish_turn", END)
    return workflow.compile(checkpointer=checkpointer)
