"""Execute one plan step; the parent graph decides what happens next."""

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.errors import GraphBubbleUp

from human_chat.agent.model_response import StepSubmissionError
from human_chat.agent.plan_execute.prompts import PLAN_STEP_PROMPT
from human_chat.agent.ask_user import ask_user
from human_chat.agent.state import ChatState, UserInteraction
from human_chat.agent.tool_calls import ExecutorReview
from human_chat.context.execution_tools import prepare_execution_tools
from human_chat.context.request import assemble_plan_request
from human_chat.execution import StepExecutionRecord, StepResultSubmission
from human_chat.logging_config import get_logger

logger = get_logger(__name__)


class StepToolLimit(ToolCallLimitMiddleware):
    def _matches_tool_filter(self, tool_call):
        # In ToolStrategy the final structured response is encoded as a tool call,
        # but the executor does not perform an external action to return its result.
        return tool_call["name"] != StepResultSubmission.__name__


def _explicit_answers(messages) -> list[UserInteraction]:
    return [
        message.artifact
        for message in messages
        if isinstance(message, ToolMessage) and message.name == "ask_user" and message.artifact is not None
    ]


def build_step_node(llm, settings, tool_registry, memory_service, reply_language: str):
    plan_step_agent = create_agent(
        model=llm,
        tools=[ask_user],
        response_format=StepResultSubmission,
        middleware=[
            ExecutorReview(tool_registry, settings),
            StepToolLimit(
                thread_limit=settings.plan_step_tool_call_limit,
                exit_behavior="error",
            ),
        ],
        name="human_chat_plan_step",
    )

    def execute_plan_step(state: ChatState, config: RunnableConfig, runtime: Runtime[dict]):
        step = state.remaining_steps[0]
        payload = {
            "resolved_request": state.resolved_request,
            "user_interactions": state.user_interactions,
            "current_step": step.model_dump(),
            "completed_step_records": [
                record.model_dump() for record in state.step_history
            ],
        }
        result = {}
        input_count = 0
        try:
            initial = prepare_execution_tools(tool_registry, runtime.context["work_dir"])
            prompt = PLAN_STEP_PROMPT + f"\n调用 ask_user 时，请用 {reply_language} 撰写问题。"
            messages, diagnostics = assemble_plan_request(
                initial.instructions + prompt, payload, state.memory_context, memory_service,
                initial.schemas, settings,
                response_format=StepResultSubmission,
            )
            if diagnostics:
                logger.info("Memory context diagnostics: %s", diagnostics)
            # Keep the last completed child state even if a later call exceeds the limit.
            input_count = len(messages)
            for snapshot in plan_step_agent.stream(
                {"messages": messages},
                config=config,
                context={**runtime.context, "initial_tools": initial},
                stream_mode="values",
            ):
                result = snapshot
            submission = StepResultSubmission.model_validate(result["structured_response"])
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

        new_messages = result.get("messages", [])[input_count:]
        answers = _explicit_answers(new_messages)
        used_ask_user = any(
            call["name"] == "ask_user"
            for message in new_messages if isinstance(message, AIMessage)
            for call in message.tool_calls
        )
        record = StepExecutionRecord(step=step, result=submission)
        return {
            "remaining_steps": state.remaining_steps[1:],
            "step_history": [*state.step_history, record],
            "user_interactions": [*state.user_interactions, *answers],
            "step_used_ask_user": used_ask_user,
        }

    return execute_plan_step
