"""Construct and run the direct-answer agent, keeping tool traces in its child graph."""

import json

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool

from human_chat.agent.state import ChatState
from human_chat.context.request import assemble_react_request
from human_chat.logging_config import get_logger
from human_chat.messages import SourceMessage, message_text
from human_chat.tool_discovery import DISCOVERY_PROMPT, ToolDiscovery
from human_chat.tool_review import ExecutorReview

logger = get_logger(__name__)


TOOL_CALLING_PROMPT = """
你可以使用当前注册的本地工具和 MCP 工具完成任务。
只有当用户问题确实需要外部信息或操作时才调用工具。
工具可能需要用户确认；系统会在执行前处理确认流程，不要绕过或虚构工具结果。
如果工具结果仍不足以回答，可以继续调用工具。
如果不需要工具，或者已经收集到足够信息，请直接给出简短结论，不要调用工具。
若必须由用户补充信息才能继续，单独调用 ask_user。收到回答后继续；收到停止或拒绝后不再追问，直接汇报已取得的结果、缺少的信息和未完成部分。
""" + DISCOVERY_PROMPT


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


def build_react_node(llm, settings, base_tools, tool_registry, memory_service, persona: str):
    react_agent = create_agent(
        model=llm,
        tools=base_tools,
        middleware=[
            ToolDiscovery(tool_registry, settings),
            ExecutorReview(),
            ToolCallLimitMiddleware(
                # The child graph is scoped to one invocation; its thread counter
                # survives approval, unlike the framework's untracked run counter.
                thread_limit=settings.react_tool_call_limit,
                exit_behavior="continue",
            ),
        ],
        name="human_chat_react",
    )

    def run_react_agent(state: ChatState, config: RunnableConfig):
        conversation, diagnostics = assemble_react_request(
            _build_system_prompt(persona, state.resolved_request),
            state.messages,
            [SourceMessage.model_validate(state.input_source).to_message()],
            state.memory_context,
            memory_service,
            [convert_to_openai_tool(tool) for tool in base_tools],
            settings,
        )
        if diagnostics:
            logger.info("Memory context diagnostics: %s", diagnostics)
        result = react_agent.invoke(
            {"messages": conversation, "loaded_tool_names": []},
            config=config,
        )
        assistant_text = message_text(result["messages"][-1])
        if not assistant_text:
            raise RuntimeError("Agent did not return a user-facing reply")
        return {"assistant_text": assistant_text}

    return run_react_agent
