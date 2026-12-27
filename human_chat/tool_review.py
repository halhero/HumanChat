"""Executor approval policy, user-input tool and public argument redaction."""

import re

from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool


# 匹配的是参数“键”而不是值。先把空格、点号、连字符等分隔形式归一化，再判断
# 常见凭据词，可覆盖 api-key、api_key、auth.token 等常用命名方式。
SENSITIVE_KEY_PATTERN = re.compile(
    r"(^|_)(authorization|cookie|credential|password|secret|token|api_key|access_key)($|_)",
    re.IGNORECASE,
)


TOOL_UNAVAILABLE = "工具不可用，未执行。"
LEGACY_SOURCE_REASON = "旧审批未记录工具来源"


def redact_tool_arguments(value):
    """递归复制参数结构，并替换名称疑似凭据的字段值。"""

    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if SENSITIVE_KEY_PATTERN.search(_normalize_key(str(key)))
                else redact_tool_arguments(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_tool_arguments(item) for item in value]
    return value


def _normalize_key(value: str) -> str:
    """把不同参数键命名风格转换成敏感词正则可识别的形式。"""

    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_")


@tool
def ask_user(question: str) -> str:
    """Ask the user for information that only the user can provide."""

    raise RuntimeError("ask_user must be resolved by HITL respond")


class _BoundToolReview(HumanInTheLoopMiddleware):
    def _process_decision(self, decision, tool_call, config):
        call, message = super()._process_decision(decision, tool_call, config)
        # HumanChat also uses reject for unavailable tools. The framework's
        # "User rejected" prefix would attribute that outcome to the user.
        if decision["type"] == "reject" and decision.get("message"):
            message = message.model_copy(update={"content": decision["message"]})
        return call, message

    def _create_action_and_config(self, tool_call, config, state, runtime):
        action, review = super()._create_action_and_config(tool_call, config, state, runtime)
        binding = state.get("call_bindings", {}).get(tool_call["id"])
        if binding is not None:
            action.update(source=binding["source"], read_only=binding["read_only"])
        return action, review


class ExecutorReview(AgentMiddleware):
    def after_model(self, state, runtime):
        messages = state["messages"]
        index = next((i for i in range(len(messages)-1, -1, -1) if isinstance(messages[i], AIMessage)), None)
        if index is None:
            return None
        reply = messages[index]
        completed = {m.tool_call_id for m in messages[index + 1:] if isinstance(m, ToolMessage)}
        bindings = state.get("call_bindings", {})
        # Replay the old checkpoint's actual interrupt, even without a bindings channel.
        # New model responses always write that channel, including when it is empty.
        legacy_names = (runtime.context or {}).get("legacy_review_names", ()) if "call_bindings" not in state else ()
        policies = {}
        pending = []
        for call in reply.tool_calls:
            if call["id"] in completed:
                continue
            name = call["name"]
            if name == "ask_user":
                decisions = ["respond", "reject"]
            elif name in legacy_names:
                decisions = ["reject"]
            elif (binding := bindings.get(call["id"])) is not None and binding["requires_confirmation"]:
                decisions = ["approve", "reject"]
            else:
                continue
            policies[name] = {"allowed_decisions": decisions}
            pending.append(call)
        if not pending:
            return None
        # approve/reject/respond never edit the call. Only return the new tool results,
        # keeping the original AI message (including non-reviewed calls) intact.
        view = reply.model_copy(update={"tool_calls": pending})
        review = _BoundToolReview(interrupt_on=policies)
        update = review.after_model({**state, "messages": [view]}, runtime)
        return {"messages": update["messages"][1:]}
