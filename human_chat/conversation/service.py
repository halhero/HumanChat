"""Coordinate active turns without exposing backend resources to FastAPI."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from typing import TYPE_CHECKING, AsyncIterator, Literal
from uuid import uuid4

from langgraph.errors import GraphDrained
from langgraph.runtime import RunControl

from human_chat.application import HumanChatApplication
from human_chat.conversation.models import (
    STREAM_END,
    ConversationEvent,
    ConversationStream,
    ConversationTurn,
    ReviewDecisionError,
    SessionBusyError,
    SessionNotFoundError,
    TurnNotFoundError,
    TurnSnapshot,
    TurnStateError,
    TurnStatus,
)
from human_chat.conversation.protocol import (
    create_pending_review,
    extract_interrupt_payloads,
    progress_event,
)
from human_chat.logging_config import get_logger
from human_chat.session_models import now_local
from human_chat.tool_review import TOOL_UNAVAILABLE

if TYPE_CHECKING:
    from human_chat.api.models import ItemizedReviewRequest, ReviewDecisionRequest


logger = get_logger(__name__)


class ConversationService:
    """Manage HTTP turn state while LangGraph owns Agent execution state."""

    def __init__(
        self,
        application: HumanChatApplication,
        *,
        retained_turns: int = 100,
    ) -> None:
        self._application = application
        self._retained_turns = max(retained_turns, 10)
        self._turns: OrderedDict[str, ConversationTurn] = OrderedDict()
        self._active_sessions: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def start_turn(
        self,
        session_id: str,
        question: str,
    ) -> ConversationStream:
        try:
            await asyncio.to_thread(self._application.get_session, session_id)
        except (FileNotFoundError, ValueError) as exc:
            raise SessionNotFoundError("会话不存在。") from exc

        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("问题不能为空。")

        async with self._lock:
            await self._recover_session_review(session_id)
            if session_id in self._active_sessions:
                raise SessionBusyError("该会话已有一轮对话正在进行。")
            turn = ConversationTurn(
                id=uuid4().hex,
                session_id=session_id,
            )
            self._remember_turn(turn)
            self._active_sessions[session_id] = turn.id
            return self._start_phase(
                turn,
                graph_input=normalized_question,
                is_resume=False,
            )

    async def resume_turn(
        self,
        turn_id: str,
        *,
        decision: ReviewDecisionRequest | ItemizedReviewRequest,
    ) -> ConversationStream:
        async with self._lock:
            turn = self._require_turn(turn_id)
            if turn.status != TurnStatus.AWAITING_REVIEW or turn.pending_review is None:
                raise TurnStateError("该对话当前不在等待确认。")
            resume_value = self._resume_value(turn.pending_review, decision, self._availability(turn.pending_review))
            turn.status = TurnStatus.RUNNING
            turn.pending_review = None
            turn.updated_at = now_local()
            return self._start_phase(
                turn,
                graph_input=resume_value,
                is_resume=True,
            )

    @staticmethod
    def _resume_value(pending_review, request: ReviewDecisionRequest | ItemizedReviewRequest,
                      availability: dict[str, str]) -> dict:
        if hasattr(request, "items") and pending_review.kind != "tool":
            raise ReviewDecisionError("逐项决定只适用于工具确认。")
        if pending_review.kind == "tool":
            ids = [item["id"] for item in pending_review.public_payload["items"]]
            rejection = "用户拒绝执行该工具调用，不要重试同一操作。"
            if hasattr(request, "items"):
                choices = {item.id: item.decision for item in request.items}
                if len(request.items) != len(ids) or len(choices) != len(ids) or choices.keys() != set(ids):
                    raise ReviewDecisionError("逐项决定与当前待审工具不匹配。")
                decisions = [choices[item_id] for item_id in ids]
            else:
                if request.decision not in {"approve", "reject"}:
                    raise ReviewDecisionError("工具确认只支持批准或拒绝。")
                decisions = [request.decision] * len(ids)
                rejection = request.message or rejection
            results = []
            unsourced_names = []
            for item, choice in zip(pending_review.public_payload["items"], decisions, strict=True):
                status = availability[item["id"]]
                if choice == "unavailable" and status != "unavailable":
                    raise ReviewDecisionError("该工具尚未确定为不可用。")
                if status == "recovering" and choice == "approve":
                    raise ReviewDecisionError("原工具正在恢复，可拒绝但暂不能同意。")
                if status == "unavailable" and choice == "approve":
                    raise ReviewDecisionError("原工具不可用，不能批准该调用。")
                if reason := item.get("unavailable_reason"):
                    unsourced_names.append(item["title"])
                    results.append({"type": "reject", "message": TOOL_UNAVAILABLE + reason})
                elif choice == "unavailable":
                    results.append({"type": "reject", "message": TOOL_UNAVAILABLE})
                else:
                    results.append({"type": "approve"} if choice == "approve" else
                                   {"type": "reject", "message": rejection})
            return {"decisions": results, **({"legacy_review_names": unsourced_names} if unsourced_names else {})}

        if pending_review.kind == "user_input":
            decision = request.decision
            if decision == "respond":
                return {
                    "decisions": [{"type": "respond", "message": request.message}]
                }
            if decision == "stop":
                return {
                    "decisions": [{
                        "type": "reject",
                        "message": "用户选择不提供该信息并停止当前步骤。",
                    }]
                }
            raise ReviewDecisionError("用户输入请求只支持回答或停止。")

        raise ReviewDecisionError("无法识别确认请求。")

    async def classify_review_speech(
        self, turn_id: str, item_id: str, text: str,
    ) -> Literal["approve", "reject"]:
        """Interpret verified final speech; never submit or resume a review here."""
        if not text.strip():
            raise ReviewDecisionError("没有有效审核发言。")
        async with self._lock:
            turn = self._require_turn(turn_id)
            review = turn.pending_review
            if turn.status != TurnStatus.AWAITING_REVIEW or not review or review.kind != "tool":
                raise TurnStateError("当前没有待确认的工具。")
            item = next((it for it in review.public_payload["items"] if it["id"] == item_id), None)
            if item is None:
                raise ReviewDecisionError("当前待审批次中没有该工具。")
        decision = await asyncio.to_thread(self._application.interpret_review_speech, item, text.strip())
        async with self._lock:
            if turn.pending_review is not review:
                raise TurnStateError("该审核请求已经结束。")
        return decision

    def _availability(self, review):
        result = {}
        for item in review.public_payload.get("items", []):
            source = review.sources[item["id"]]
            result[item["id"]] = self._application.tool_availability(item["title"], source) if source else "unavailable"
        return result

    async def cancel_turn(self, turn_id: str) -> TurnStatus:
        async with self._lock:
            turn = self._require_turn(turn_id)
            if turn.status == TurnStatus.AWAITING_REVIEW:
                await asyncio.to_thread(
                    self._application.discard_pending_turn, turn.session_id
                )
                turn.status = TurnStatus.CANCELLED
                turn.pending_review = None
                turn.updated_at = now_local()
                self._release_session(turn)
                return turn.status
            if turn.status == TurnStatus.RUNNING:
                turn.status = TurnStatus.CANCELLING
                turn.updated_at = now_local()
                if turn.control is not None:
                    turn.control.request_drain("user_cancelled")
                return turn.status
            if turn.status == TurnStatus.CANCELLING:
                return turn.status
            raise TurnStateError("该对话已经结束，无法取消。")

    async def get_session_turn(self, session_id: str) -> TurnSnapshot | None:
        try:
            await asyncio.to_thread(self._application.get_session, session_id)
        except (FileNotFoundError, ValueError) as exc:
            raise SessionNotFoundError("会话不存在。") from exc
        async with self._lock:
            await self._recover_session_review(session_id)
            turn_id = self._active_sessions.get(session_id)
            if turn_id is None:
                return None
            return self._snapshot(self._require_turn(turn_id))

    async def get_turn(self, turn_id: str) -> TurnSnapshot:
        async with self._lock:
            turn = self._require_turn(turn_id)
            return self._snapshot(turn)

    def _snapshot(self, turn: ConversationTurn) -> TurnSnapshot:
        review = turn.pending_review
        payload = review.public_payload if review else None
        if review and review.kind == "tool":
            availability = self._availability(review)
            payload = {**payload, "items": [{**item, "availability": availability[item["id"]]}
                                            for item in payload["items"]]}
        return TurnSnapshot(
            id=turn.id,
            session_id=turn.session_id,
            status=turn.status,
            review=payload,
        )

    async def _recover_session_review(self, session_id: str) -> None:
        # Called under the service lock: HTTP requests cannot concurrently recover
        # two turn ids for the same checkpoint or bypass an existing approval.
        if session_id in self._active_sessions:
            return
        payload = await asyncio.to_thread(
            self._application.get_pending_review, session_id
        )
        if payload is None:
            return
        turn = ConversationTurn(
            id=uuid4().hex,
            session_id=session_id,
            status=TurnStatus.AWAITING_REVIEW,
            pending_review=create_pending_review(payload),
        )
        self._remember_turn(turn)
        self._active_sessions[session_id] = turn.id

    async def iter_events(
        self,
        stream: ConversationStream,
    ) -> AsyncIterator[ConversationEvent]:
        while True:
            try:
                item = await asyncio.wait_for(stream.queue.get(), timeout=15)
            except TimeoutError:
                yield ConversationEvent(
                    type="heartbeat",
                    data={"time": now_local().isoformat()},
                )
                continue
            if item is STREAM_END:
                return
            yield item

    async def disconnect(self, turn_id: str) -> None:
        try:
            snapshot = await self.get_turn(turn_id)
            if snapshot.status in {TurnStatus.RUNNING, TurnStatus.CANCELLING}:
                await self.cancel_turn(turn_id)
        except (TurnNotFoundError, TurnStateError):
            return

    async def shutdown(self) -> None:
        async with self._lock:
            tasks = []
            for turn in self._turns.values():
                if turn.status in {TurnStatus.RUNNING, TurnStatus.CANCELLING}:
                    if turn.control is not None:
                        turn.control.request_drain("application_shutdown")
                    if turn.task is not None:
                        tasks.append(turn.task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _start_phase(
        self,
        turn: ConversationTurn,
        *,
        graph_input: str | dict,
        is_resume: bool,
    ) -> ConversationStream:
        queue: asyncio.Queue = asyncio.Queue()
        control = RunControl()
        turn.control = control
        turn.task = asyncio.create_task(
            self._run_phase(
                turn,
                queue,
                graph_input=graph_input,
                is_resume=is_resume,
                control=control,
            ),
            name=f"human-chat-turn-{turn.id}",
        )
        return ConversationStream(turn_id=turn.id, queue=queue)

    async def _run_phase(
        self,
        turn: ConversationTurn,
        queue: asyncio.Queue,
        *,
        graph_input: str | dict,
        is_resume: bool,
        control: RunControl,
    ) -> None:
        queue.put_nowait(
            ConversationEvent(
                type="turn.resumed" if is_resume else "turn.started",
                data={"turn_id": turn.id, "session_id": turn.session_id},
            )
        )
        loop = asyncio.get_running_loop()
        try:
            review = await asyncio.to_thread(
                self._execute_phase,
                turn,
                queue,
                loop,
                graph_input,
                is_resume,
                control,
            )
        except GraphDrained:
            await self._finish_turn(turn, queue, TurnStatus.CANCELLED)
        except Exception:
            logger.exception("Conversation turn %s failed", turn.id)
            await self._finish_turn(turn, queue, TurnStatus.FAILED)
        else:
            async with self._lock:
                if turn.status == TurnStatus.CANCELLING:
                    await asyncio.to_thread(
                        self._application.discard_pending_turn, turn.session_id
                    )
                    turn.status = TurnStatus.CANCELLED
                    self._release_session(turn)
                    queue.put_nowait(
                        ConversationEvent("turn.cancelled", {"turn_id": turn.id})
                    )
                elif review is not None:
                    turn.status = TurnStatus.AWAITING_REVIEW
                    turn.pending_review = review
                    queue.put_nowait(
                        ConversationEvent(
                            "review.required",
                            {"turn_id": turn.id, **review.public_payload},
                        )
                    )
                else:
                    turn.status = TurnStatus.COMPLETED
                    self._release_session(turn)
                    queue.put_nowait(
                        ConversationEvent("turn.completed", {"turn_id": turn.id})
                    )
                turn.updated_at = now_local()
        finally:
            turn.control = None
            queue.put_nowait(STREAM_END)

    def _execute_phase(
        self,
        turn: ConversationTurn,
        queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
        graph_input: str | dict,
        is_resume: bool,
        control: RunControl,
    ):
        def emit(event: ConversationEvent) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        stream = (
            self._application.resume_turn(
                turn.session_id,
                graph_input,
                control=control,
            )
            if is_resume
            else self._application.stream_turn(
                turn.session_id,
                graph_input,
                control=control,
            )
        )
        review = None
        speech_text = None
        announced_stages: set[str] = set()
        for mode, data in stream:
            if mode == "custom" and isinstance(data, dict) and "speech_text" in data:
                speech_text = data["speech_text"]
                continue
            if mode != "updates" or not isinstance(data, dict):
                continue
            if control.drain_requested:
                continue
            payloads = extract_interrupt_payloads(data)
            if payloads:
                review = create_pending_review(payloads[0])
                continue
            for node_name, update in data.items():
                if not isinstance(update, dict):
                    continue
                progress = progress_event(node_name, announced_stages)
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

    async def _finish_turn(
        self,
        turn: ConversationTurn,
        queue: asyncio.Queue,
        status: TurnStatus,
    ) -> None:
        if status == TurnStatus.CANCELLED:
            await asyncio.to_thread(
                self._application.discard_pending_turn, turn.session_id
            )
        async with self._lock:
            turn.status = status
            turn.updated_at = now_local()
            self._release_session(turn)
            if status == TurnStatus.CANCELLED:
                event = ConversationEvent("turn.cancelled", {"turn_id": turn.id})
            else:
                event = ConversationEvent(
                    "turn.failed",
                    {
                        "turn_id": turn.id,
                        "message": "本轮对话未能完成，请稍后重试。",
                    },
                )
            queue.put_nowait(event)

    def _remember_turn(self, turn: ConversationTurn) -> None:
        self._turns[turn.id] = turn
        self._turns.move_to_end(turn.id)
        for turn_id, candidate in list(self._turns.items()):
            if len(self._turns) <= self._retained_turns:
                break
            if candidate.status in {
                TurnStatus.COMPLETED,
                TurnStatus.CANCELLED,
                TurnStatus.FAILED,
            }:
                self._turns.pop(turn_id)

    def _require_turn(self, turn_id: str) -> ConversationTurn:
        try:
            return self._turns[turn_id]
        except KeyError as exc:
            raise TurnNotFoundError("对话任务不存在或已经过期。") from exc

    def _release_session(self, turn: ConversationTurn) -> None:
        if self._active_sessions.get(turn.session_id) == turn.id:
            self._active_sessions.pop(turn.session_id, None)
