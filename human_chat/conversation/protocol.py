"""Translate private LangGraph events into a stable browser-facing protocol."""

from typing import Any

from human_chat.conversation.models import (
    ConversationEvent,
    PendingReview,
    ReviewDecisionError,
)
from human_chat.tool_review import LEGACY_SOURCE_REASON, redact_tool_arguments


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


def create_pending_review(payload: Any) -> PendingReview:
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

        items, sources = [], {}
        for index, action in enumerate(action_requests):
            item_id = f"{payload['interrupt_id']}:{index}"
            source = action.get("source")
            sources[item_id] = source if isinstance(source, str) and source.strip() else None
            item = {
                "id": item_id, "title": action["name"],
                "description": "只读外部操作" if action.get("read_only") else "可能修改外部状态",
                "details": redact_tool_arguments(action["args"]),
            }
            if not sources[item_id]:
                item.update(availability="unavailable", unavailable_reason=LEGACY_SOURCE_REASON)
            items.append(item)
        return PendingReview(kind="tool", sources=sources, public_payload={
            "kind": "tool", "title": "确认外部操作",
            "description": "此操作可能影响外部数据，请确认后继续。", "items": items,
        })

    raise ReviewDecisionError("暂不支持这种确认请求。")
