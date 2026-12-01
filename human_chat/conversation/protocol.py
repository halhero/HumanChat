"""Translate private LangGraph events into a stable browser-facing protocol."""

from collections.abc import Callable
from typing import Any

from human_chat.conversation.models import (
    ConversationEvent,
    PendingReview,
    ReviewDecisionError,
)
from human_chat.tool_review import ToolReviewRequest


def extract_interrupt_payloads(update: dict) -> list[Any]:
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


def progress_event(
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


def create_pending_review(
    payload: Any,
    *,
    build_tool_review: Callable[[list], ToolReviewRequest],
) -> PendingReview:
    if not isinstance(payload, dict):
        raise ReviewDecisionError("无法识别确认请求。")

    action_requests = payload.get("action_requests")
    if isinstance(action_requests, list) and action_requests:
        if any(action.get("name") == "ask_user" for action in action_requests):
            if len(action_requests) != 1 or action_requests[0].get("name") != "ask_user":
                raise ReviewDecisionError("不支持同时请求用户输入和普通工具。")
            return PendingReview(
                kind="user_input",
                public_payload={
                    "kind": "user_input",
                    "question": action_requests[0].get("args", {}).get(
                        "question", ""
                    ),
                },
            )

        request = build_tool_review(action_requests)
        batch_id = payload.get("interrupt_id")
        if not batch_id and any(not call.call_id for call in request.calls):
            raise ReviewDecisionError("无法识别当前工具审批批次。")
        return PendingReview(
            kind="tool",
            public_payload={
                "kind": "tool",
                "title": "确认外部操作",
                "description": "此操作可能影响外部数据，请确认后继续。",
                "items": [
                    {
                        "id": call.call_id or f"{batch_id}:{index}",
                        "title": call.name,
                        "description": (
                            "只读外部操作"
                            if call.read_only
                            else "可能修改外部状态"
                        ),
                        "details": call.arguments,
                    }
                    for index, call in enumerate(request.calls)
                ],
            },
        )

    raise ReviewDecisionError("暂不支持这种确认请求。")
