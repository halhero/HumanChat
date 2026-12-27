"""Validate one execution-model batch before it can enter the graph."""

from langchain.agents.middleware import ModelResponse
from langchain.agents.structured_output import StructuredOutputValidationError
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import ensure_config, merge_configs, set_config_context
from pydantic import ValidationError

from human_chat.context.execution_tools import check_model_budget
from human_chat.execution import StepResultSubmission


class StepSubmissionError(ValueError):
    """The step produced no valid submission after its one correction."""


_PARSE = "上一次回复中的部分工具调用参数无法解析为合法的 JSON。本批工具均未执行，请重新生成调用并确保参数格式正确。"
_SUBMIT = "请根据已有工具结果，单独提交符合格式的当前步骤结果。不要再调用业务工具。"
_CONFLICT = "本次步骤提交与其他工具调用同时出现，未被采纳。请根据实际调用结果继续，需要提交时请单独提交。"


class _StepReply(BaseCallbackHandler):
    """LangChain can fail to construct a submission receipt before handler returns."""

    message: AIMessage | None = None

    def on_llm_end(self, response, **kwargs):
        self.message = response.generations[0][0].message


def _step_response(request, handler):
    capture = _StepReply()
    config = merge_configs(ensure_config(), {"callbacks": [capture]})
    try:
        with set_config_context(config) as context:
            return context.run(handler, request)
    except StructuredOutputValidationError as exc:
        return ModelResponse(result=[exc.ai_message])
    except ValidationError as exc:
        # Only recover the observed ToolMessage(id=None) error. Other failures propagate.
        message = capture.message
        errors = exc.errors()
        if not (
            exc.title == "ToolMessage" and len(errors) == 1
            and errors[0]["loc"] == ("tool_call_id",) and errors[0]["input"] is None
            and message is not None
            and any(c["name"] == StepResultSubmission.__name__ and c["id"] is None for c in message.tool_calls)
        ):
            raise
        return ModelResponse(result=[message])


def _batch_issue(message):
    if message.invalid_tool_calls:
        return "部分工具调用参数无法解析为合法 JSON，本批未执行。", _PARSE
    ids = [call["id"] for call in message.tool_calls]
    if any(not key or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        return "工具调用 ID 缺失、为空或重复，本批未执行。", None
    return None


def _review_step(message, response):
    submissions = [c for c in message.tool_calls if c["name"] == StepResultSubmission.__name__]
    if len(submissions) < len(message.tool_calls):
        if not submissions:
            return response
        # LangChain 1.7.1 ignores error receipts for its structured-output stop condition.
        receipts = [ToolMessage(name=c["name"], tool_call_id=c["id"], content=_CONFLICT, status="error")
                    for c in submissions]
        return ModelResponse(result=[message, *receipts])
    if len(submissions) <= 1 and isinstance(response.structured_response, StepResultSubmission):
        return response
    return None


def checked_model_response(request, handler, settings):
    """All correction types share a single extra request, not a retry of the graph."""
    step = request.response_format is not None
    for attempt in range(2):
        response = _step_response(request, handler) if step else handler(request)
        message = next(m for m in response.result if isinstance(m, AIMessage))
        issue = _batch_issue(message)
        if issue:
            reason, prompt = issue
            if attempt:
                raise ValueError(reason)
        elif not step:
            return response, request.tools
        elif (accepted := _review_step(message, response)) is not None:
            return accepted, request.tools
        else:
            if attempt:
                raise StepSubmissionError("已重新请求一次模型，仍未取得符合格式要求的步骤结果。此前的工具操作可能已经生效。")
            prompt = _SUBMIT
            request = request.override(tools=[])
        if prompt:
            request = request.override(messages=[*request.messages, SystemMessage(content=prompt)])
        check_model_budget(request, settings)
