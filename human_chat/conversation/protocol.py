"""Translate private LangGraph events into a stable browser-facing protocol."""

from collections.abc import Callable, Iterable
from typing import Any

from human_chat.conversation.models import (
    ConversationEvent,
    ReviewDecisionError,
    UserInputReview,
)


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
            payloads.append(value)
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


def create_pending_review(payload: dict) -> UserInputReview:
    actions = payload.get("action_requests", [])
    if len(actions) == 1 and actions[0].get("name") == "ask_user":
        return UserInputReview(actions[0]["args"]["question"])
    raise ReviewDecisionError("暂不支持这种确认请求。")


def relay_graph_events(
    stream: Iterable[tuple[str, Any]],
    emit: Callable[[ConversationEvent], None],
) -> UserInputReview | None:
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


def public_review(review: UserInputReview) -> dict:
    return {"kind": "user_input", "question": review.question}
