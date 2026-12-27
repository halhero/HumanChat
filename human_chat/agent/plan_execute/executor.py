"""Execute one plan step; the parent graph decides what happens next."""

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.errors import GraphBubbleUp

from human_chat.agent.model_response import StepSubmissionError
from human_chat.agent.plan_execute.prompts import PLAN_STEP_PROMPT
from human_chat.agent.state import ChatState
from human_chat.context.request import assemble_plan_request
from human_chat.execution import StepExecutionRecord, StepResultSubmission
from human_chat.logging_config import get_logger
from human_chat.tool_discovery import ToolDiscovery
from human_chat.tool_review import ExecutorReview

logger = get_logger(__name__)


class StepToolLimit(ToolCallLimitMiddleware):
    def _matches_tool_filter(self, tool_call):
        # In ToolStrategy the final structured response is encoded as a tool call,
        # but the executor does not perform an external action to return its result.
        return tool_call["name"] != StepResultSubmission.__name__


def build_step_node(llm, settings, base_tools, tool_registry, memory_service, reply_language: str):
    plan_step_agent = create_agent(
        model=llm,
        tools=base_tools,
        response_format=StepResultSubmission,
        middleware=[
            ToolDiscovery(tool_registry, settings),
            ExecutorReview(),
            StepToolLimit(
                thread_limit=settings.plan_step_tool_call_limit,
                exit_behavior="error",
            ),
        ],
        name="human_chat_plan_step",
    )

    def execute_plan_step(state: ChatState, config: RunnableConfig):
        step = state.remaining_steps[0]
        payload = {
            "resolved_request": state.resolved_request,
            "current_step": step.model_dump(),
            "completed_step_records": [
                record.model_dump() for record in state.step_history
            ],
        }
        used_ask_user = False
        try:
            names = [name for name in step.suggested_tool_names if name in tool_registry]
            prompt = PLAN_STEP_PROMPT + f"\n调用 ask_user 时，请用 {reply_language} 撰写问题。"
            tools = [*base_tools, *(tool_registry.get_tool(name) for name in names)]
            messages, diagnostics = assemble_plan_request(
                prompt, payload, state.memory_context, memory_service,
                [convert_to_openai_tool(tool) for tool in tools], settings,
                response_format=StepResultSubmission,
            )
            if diagnostics:
                logger.info("Memory context diagnostics: %s", diagnostics)
            result = plan_step_agent.invoke(
                {"loaded_tool_names": names, "messages": messages},
                config=config,
            )
            submission = StepResultSubmission.model_validate(result["structured_response"])
            used_ask_user = any(
                tool_call.get("name") == "ask_user"
                for message in result["messages"]
                if isinstance(message, AIMessage)
                for tool_call in message.tool_calls
            )
        except StepSubmissionError as exc:
            submission = StepResultSubmission(status="failed", result=str(exc))
        except ToolCallLimitExceededError:
            submission = StepResultSubmission(
                status="failed",
                result="当前步骤达到工具调用上限，未能满足成功标准。",
            )
        except GraphBubbleUp:
            raise
        except Exception as exc:
            reason = str(exc).strip()
            detail = f": {reason[:300]}" if reason else ""
            submission = StepResultSubmission(
                status="failed",
                result=f"当前步骤执行失败（{type(exc).__name__}{detail}）。",
            )

        record = StepExecutionRecord(step=step, result=submission)
        return {
            "remaining_steps": state.remaining_steps[1:],
            "step_history": [*state.step_history, record],
            "step_used_ask_user": used_ask_user,
        }

    return execute_plan_step
