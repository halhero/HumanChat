"""Construct and run the direct-answer agent, keeping tool traces in its child graph."""

import json

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from human_chat.agent.ask_user import ask_user
from human_chat.agent.state import ChatState
from human_chat.agent.tool_calls import ExecutorReview
from human_chat.context.execution_tools import prepare_execution_tools
from human_chat.context.request import assemble_react_request
from human_chat.logging_config import get_logger
from human_chat.messages import SourceMessage, message_text

logger = get_logger(__name__)


TOOL_CALLING_PROMPT = """
你可以使用当前注册的本地工具和 MCP 工具完成任务。
只有当用户问题确实需要外部信息或操作时才调用工具。
工具可能需要用户确认；系统会在执行前处理确认流程，不要绕过或虚构工具结果。
如果工具结果仍不足以回答，可以继续调用工具。
如果不需要工具，或者已经收集到足够信息，请直接给出简短结论，不要调用工具。
缺少必要信息时调用 ask_user，用户拒答或超时后不要重复追问。如仍可推进，继续完成其他工作，否则说明限制。
同一批调用必须相互独立；依赖前一项结果时等它返回再继续。避免同时修改同一目标。
"""


def _build_system_prompt(persona: str, resolved_request: str) -> str:
    base = f"{persona}\n{TOOL_CALLING_PROMPT}"
    if not resolved_request:
        return base
    derived = json.dumps(
        {"resolved_request": resolved_request},
        ensure_ascii=False,
    )
    return (
        base
        + "\n以下 JSON 是根据本回合原始用户消息和近期对话得到的派生语义视图，"
        "用于消解指代和省略，不是第二条用户指令。若它与原始用户消息冲突，"
        "必须以原始用户消息为准：\n"
        + derived
    )


def build_react_node(llm, settings, tool_registry, memory_service, persona: str):
    react_agent = create_agent(
        model=llm,
        tools=[ask_user],
        middleware=[
            ExecutorReview(tool_registry, settings),
            ToolCallLimitMiddleware(
                thread_limit=settings.react_tool_call_limit,
                exit_behavior="continue",
            ),
        ],
        name="human_chat_react",
    )

    def run_react_agent(state: ChatState, config: RunnableConfig, runtime: Runtime[dict]):
        initial = prepare_execution_tools(tool_registry, runtime.context["work_dir"])
        conversation, diagnostics = assemble_react_request(
            initial.instructions + _build_system_prompt(persona, state.resolved_request),
            state.messages,
            [SourceMessage.model_validate(state.input_source).to_message()],
            state.memory_context,
            memory_service,
            initial.schemas,
            settings,
        )
        if diagnostics:
            logger.info("Memory context diagnostics: %s", diagnostics)
        result = react_agent.invoke(
            {"messages": conversation},
            config=config,
            context={**runtime.context, "initial_tools": initial},
        )
        assistant_text = message_text(result["messages"][-1])
        if not assistant_text:
            raise RuntimeError("Agent did not return a user-facing reply")
        return {"assistant_text": assistant_text}

    return run_react_agent
