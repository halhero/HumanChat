"""Per-item decisions on a running turn, separate from graph interrupts."""

import asyncio
import json
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from langgraph.errors import GraphDrained

from human_chat.conversation.models import (
    ConversationEvent, ConversationTurn, ReviewDecisionError, ReviewNotPending, TurnStatus,
)
from human_chat.session_workspace import WorkspaceError, require_workspace
from human_chat.tool_review import redact_tool_arguments


@dataclass(frozen=True)
class ApprovalRequest:
    tool_call_id: str
    title: str
    # Only display rows prepared for this operation, never the raw execution request.
    details: tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class UserInputRequest:
    tool_call_id: str
    question: str


ApprovalDecision = Literal["approve", "reject", "timeout"]


@dataclass(frozen=True)
class UserInputResult:
    decision: Literal["respond", "decline", "timeout"]
    message: str | None = None


@dataclass
class _Pending:
    request: ApprovalRequest | UserInputRequest
    future: Future
    timer: asyncio.TimerHandle


def _public_item(item_id: str, request: ApprovalRequest | UserInputRequest) -> dict:
    if isinstance(request, UserInputRequest):
        return {"item_id": item_id, "kind": "user_input", "question": request.question}
    details = []
    for label, value in request.details:
        value = redact_tool_arguments({label: value})[label]
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False)
        details.append({"label": label, "value": value})
    return {"item_id": item_id, "kind": "tool", "title": request.title, "details": details}


def _validate_decision(request, payload: dict) -> ApprovalDecision | UserInputResult:
    choice = payload.get("decision")
    if isinstance(request, ApprovalRequest):
        if choice not in ("approve", "reject") or payload.keys() != {"decision"}:
            raise ReviewDecisionError("这是一项工具审批，只能批准或拒绝执行。")
        return choice
    if choice == "decline" and payload.keys() == {"decision"}:
        return UserInputResult("decline")
    if choice != "respond" or payload.keys() - {"decision", "message"}:
        raise ReviewDecisionError("这是一项提问，只能回答或拒答。")
    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ReviewDecisionError("请填写回答内容。")
    return UserInputResult("respond", message)


class TurnInteractions:
    """Only the owning event loop touches the pending table and its timers."""

    def __init__(self, turn: ConversationTurn, queue: asyncio.Queue):
        self._turn = turn
        self._queue = queue
        self._loop = asyncio.get_running_loop()
        self._pending: dict[str, _Pending] = {}

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        return self._wait(request)

    def request_user_input(self, request: UserInputRequest) -> UserInputResult:
        return self._wait(request)

    def _wait(self, request):
        # Called on the tool thread. Its sole deadline belongs to the event loop.
        future = Future()
        self._loop.call_soon_threadsafe(self._register, request, future)
        try:
            return future.result()
        except CancelledError as exc:
            raise GraphDrained("turn stopped") from exc

    def check_start(self, *, approved: bool) -> None:
        """Last check on the tool thread. Only explicit approvals recheck the directory."""
        control = self._turn.control
        if control is None or control.drain_requested:
            raise GraphDrained("turn stopped")
        if approved:
            try:
                require_workspace(self._turn.session_id)
            except WorkspaceError as exc:
                # Signal siblings immediately; only the event loop closes Futures and timers.
                control.request_drain("workspace_unavailable")
                self._loop.call_soon_threadsafe(self._turn.request_stop, "workspace_unavailable", exc)
                raise GraphDrained("workspace_unavailable") from exc
            if control.drain_requested:
                raise GraphDrained("turn stopped")

    def _register(self, request, future: Future) -> None:
        if (self._turn.status != TurnStatus.RUNNING or self._turn.interactions is not self
                or self._turn.control.drain_requested):
            future.cancel()
            return
        item_id = None
        try:
            item_id = uuid4().hex
            timer = self._loop.call_at(self._loop.time() + 300, self._settle, item_id)
            self._pending[item_id] = _Pending(request, future, timer)
            self._notify()
        except Exception as exc:
            # A failed timer or initial notification must not strand a waiting thread.
            pending = self._pending.pop(item_id, None) if item_id is not None else None
            if pending is not None:
                pending.timer.cancel()
            future.set_exception(exc)

    def _notify(self, expired: str | None = None) -> None:
        items = [_public_item(key, item.request) for key, item in self._pending.items()]
        data = {"turn_id": self._turn.id, "items": items}
        if expired is not None:
            data["expired_item_id"] = expired
        self._queue.put_nowait(ConversationEvent("review.updated", data))

    def submit(self, item_id: str, payload: dict) -> None:
        pending = self._pending.get(item_id)
        if pending is None or not self._settle(item_id, _validate_decision(pending.request, payload)):
            raise ReviewNotPending()

    def _settle(self, item_id: str, decision: ApprovalDecision | UserInputResult | None = None) -> bool:
        # No await between checking the deadline and removing the item. In particular,
        # a late POST cannot win just because the timer callback hasn't run yet.
        pending = self._pending.get(item_id)
        if pending is None:
            return False
        deadline = pending.timer.when()
        expired = self._loop.time() >= deadline
        if expired:
            decision = "timeout" if isinstance(pending.request, ApprovalRequest) else UserInputResult("timeout")
        elif decision is None:
            try:
                pending.timer = self._loop.call_at(deadline, self._settle, item_id)
            except Exception as exc:
                del self._pending[item_id]
                pending.timer.cancel()
                pending.future.set_exception(exc)
                self._notify()
            return False
        del self._pending[item_id]
        pending.timer.cancel()
        pending.future.set_result(decision)
        self._notify(item_id if expired else None)
        return not expired

    def close(self) -> None:
        for pending in self._pending.values():
            pending.timer.cancel()
            pending.future.cancel()
        self._pending.clear()
