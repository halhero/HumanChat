"""Streaming conversation, review and cancellation endpoints."""

from fastapi import APIRouter, Request

from human_chat.api.dependencies import ConversationServiceDependency
from human_chat.api.errors import ApiError
from human_chat.api.models import (
    CancelTurnResponse,
    StartTurnRequest,
    TurnStatusResponse,
)
from human_chat.api.sse import conversation_stream_response
from human_chat.conversation.models import ItemizedReviewRequest, ReviewDecisionRequest, ReviewNotPending
from human_chat.conversation import (
    ReviewDecisionError,
    SessionBusyError,
    SessionNotFoundError,
    TurnNotFoundError,
    TurnSnapshot,
    TurnStateError,
)


router = APIRouter(tags=["turns"])


@router.get("/sessions/{session_id}/turn", response_model=TurnStatusResponse | None)
async def get_session_turn(
    session_id: str,
    conversations: ConversationServiceDependency,
) -> TurnSnapshot | None:
    try:
        return await conversations.get_session_turn(session_id)
    except SessionNotFoundError as exc:
        raise ApiError(404, "session_not_found", str(exc)) from exc


@router.post("/sessions/{session_id}/turns")
async def start_turn(
    session_id: str,
    payload: StartTurnRequest,
    request: Request,
    conversations: ConversationServiceDependency,
):
    try:
        stream = await conversations.start_turn(session_id, payload.message)
    except SessionNotFoundError as exc:
        raise ApiError(404, "session_not_found", str(exc)) from exc
    except SessionBusyError as exc:
        raise ApiError(409, "session_busy", str(exc)) from exc
    return conversation_stream_response(request, conversations, stream)


@router.get("/turns/{turn_id}", response_model=TurnStatusResponse)
async def get_turn(
    turn_id: str,
    conversations: ConversationServiceDependency,
) -> TurnSnapshot:
    try:
        return await conversations.get_turn(turn_id)
    except TurnNotFoundError as exc:
        raise ApiError(404, "turn_not_found", str(exc)) from exc


@router.post("/turns/{turn_id}/reviews/{item_id}/decision")
async def decide_review_item(
    turn_id: str,
    item_id: str,
    payload: dict,
    conversations: ConversationServiceDependency,
) -> dict[str, bool]:
    try:
        conversations.submit_review(turn_id, item_id, payload)
    except TurnNotFoundError as exc:
        raise ApiError(404, "turn_not_found", str(exc)) from exc
    except ReviewNotPending as exc:
        raise ApiError(404, "review_not_pending", str(exc)) from exc
    except ReviewDecisionError as exc:
        raise ApiError(400, "invalid_review_decision", str(exc)) from exc
    return {"decision_accepted": True}


@router.post("/turns/{turn_id}/decision")
async def decide_turn(
    turn_id: str,
    payload: ReviewDecisionRequest | ItemizedReviewRequest,
    request: Request,
    conversations: ConversationServiceDependency,
):
    try:
        stream = await conversations.resume_turn(
            turn_id,
            decision=payload,
        )
    except TurnNotFoundError as exc:
        raise ApiError(404, "turn_not_found", str(exc)) from exc
    except ReviewDecisionError as exc:
        raise ApiError(400, "invalid_review_decision", str(exc)) from exc
    except TurnStateError as exc:
        raise ApiError(409, "invalid_turn_decision", str(exc)) from exc
    return conversation_stream_response(request, conversations, stream)


@router.post("/turns/{turn_id}/cancel", response_model=CancelTurnResponse)
async def cancel_turn(
    turn_id: str,
    conversations: ConversationServiceDependency,
) -> CancelTurnResponse:
    try:
        turn_status = await conversations.cancel_turn(turn_id)
    except TurnNotFoundError as exc:
        raise ApiError(404, "turn_not_found", str(exc)) from exc
    except TurnStateError as exc:
        raise ApiError(409, "turn_already_finished", str(exc)) from exc
    return CancelTurnResponse(id=turn_id, status=turn_status)
