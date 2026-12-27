"""Translate private LangGraph events into a stable browser-facing protocol."""

from collections.abc import Callable, Iterable
from typing import Any

from human_chat.conversation.models import (
    ConversationEvent,
    PendingReview,
    PendingToolCall,
    ReviewDecisionError,
    ToolReview,
    UserInputReview,
)
from human_chat.tool_review import LEGACY_SOURCE_REASON, redact_tool_arguments


def _extract_interrupt_payloads(update: dict) -> list[Any]:
    interrupts = update.get("__interrupt__") or []
    if not isinstance(interrupts, (list, tuple)):
        interrupts = [interrupts]

    payloads = []
    for item in interrupts:
        value = getattr(item, "value", None)
        if value is None and isinstance(item, dict):
            value = item.get("value", item)
        if isinstance(value, dict):
            interrupt_id = item.get("id") if isinstance(item, dict) else item.id
            payloads.append({**value, "interrupt_id": interrupt_id})
        elif value is not None:
            raise ReviewDecisionError("无法识别确认请求。")
    return payloads


def _progress_event(
    node_name: str,
    announced_stages: set[str],
) -> ConversationEvent | None:
    stages = {
        "understand_request": ("thinking", "正在理解你的问题"),
        "run_react_agent": ("working", "正在获取回答所需的信息"),
        "create_plan": ("working", "正在规划执行步骤"),
        "execute_plan_step": ("working", "正在执行计划"),
        "summarize_plan_result": ("writing", "正在整理执行结果"),
        "finalize_reply": ("writing", "正在生成回复"),
    }
    stage = stages.get(node_name)
    if stage is None or stage[0] in announced_stages:
        return None
    announced_stages.add(stage[0])
    return ConversationEvent(
        type="turn.progress",
        data={"stage": stage[0], "message": stage[1]},
    )


def create_pending_review(payload: Any) -> PendingReview:
    if not isinstance(payload, dict):
        raise ReviewDecisionError("无法识别确认请求。")

    action_requests = payload.get("action_requests")
    if isinstance(action_requests, list) and action_requests:
        if any(action.get("name") == "ask_user" for action in action_requests):
            if len(action_requests) != 1 or action_requests[0].get("name") != "ask_user":
                raise ReviewDecisionError("不支持同时请求用户输入和普通工具。")
            return UserInputReview(action_requests[0].get("args", {}).get("question", ""))

        items = []
        for index, action in enumerate(action_requests):
            source = action.get("source")
            items.append(PendingToolCall(
                id=f"{payload['interrupt_id']}:{index}",
                name=action["name"],
                source=source if isinstance(source, str) and source.strip() else None,
                details=redact_tool_arguments(action["args"]),
            ))
        return ToolReview(tuple(items))

    raise ReviewDecisionError("暂不支持这种确认请求。")


def relay_graph_events(
    stream: Iterable[tuple[str, Any]],
    emit: Callable[[ConversationEvent], None],
) -> PendingReview | None:
    """Translate one execution phase. A pending review pauses, not completes, the turn."""
    review = None
    speech_text = None
    announced_stages: set[str] = set()
    for mode, data in stream:
        if mode == "custom" and isinstance(data, dict) and "speech_text" in data:
            speech_text = data["speech_text"]
            continue
        if mode != "updates" or not isinstance(data, dict):
            continue
        payloads = _extract_interrupt_payloads(data)
        if payloads:
            review = create_pending_review(payloads[0])
            continue
        for node_name, update in data.items():
            if not isinstance(update, dict):
                continue
            progress = _progress_event(node_name, announced_stages)
            if progress is not None:
                emit(progress)
            if node_name == "finalize_reply" and update.get("assistant_text"):
                emit(
                    ConversationEvent(
                        "message.completed",
                        {
                            "message": {
                                "id": update["messages"][-1].id,
                                "role": "assistant",
                                "content": update["assistant_text"],
                            },
                            **({"speech_text": speech_text} if speech_text else {}),
                        },
                    )
                )
    return review

def public_tool_item(item: PendingToolCall, availability: str | None = None) -> dict:
    data = {
        "id": item.id, "title": item.name,
        "description": ("实际行为由第三方工具决定。" if item.source and item.source.startswith("mcp:")
                        else "请确认本次工具调用及其参数。"),
        "details": item.details,
    }
    if item.source is None:
        data.update(availability="unavailable", unavailable_reason=LEGACY_SOURCE_REASON)
    elif availability is not None:
        data["availability"] = availability
    return data


def public_review(review: PendingReview, availability: dict[str, str] | None = None) -> dict:
    if isinstance(review, UserInputReview):
        return {"kind": "user_input", "question": review.question}
    items = [public_tool_item(item, availability[item.id] if availability is not None else None)
             for item in review.items]
    return {"kind": "tool", "title": "确认外部操作",
            "description": "此操作可能影响外部数据，请确认后继续。", "items": items}
