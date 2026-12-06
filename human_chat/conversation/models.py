"""In-process turn models and expected conversation errors."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from langgraph.runtime import RunControl

STREAM_END = object()


class TurnStatus(StrEnum):
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    FAILED = "failed"


class ConversationError(RuntimeError):
    pass


class SessionNotFoundError(ConversationError):
    pass


class SessionBusyError(ConversationError):
    pass


class TurnNotFoundError(ConversationError):
    pass


class TurnStateError(ConversationError):
    pass


class ReviewDecisionError(ConversationError):
    pass


@dataclass(frozen=True)
class ConversationEvent:
    type: str
    data: dict[str, Any]


@dataclass(frozen=True)
class PendingToolCall:
    id: str
    name: str
    source: str | None
    read_only: bool
    details: dict[str, Any]


@dataclass(frozen=True)
class ToolReview:
    items: tuple[PendingToolCall, ...]


@dataclass(frozen=True)
class UserInputReview:
    question: str


PendingReview = ToolReview | UserInputReview


@dataclass
class ConversationTurn:
    id: str
    session_id: str
    status: TurnStatus = TurnStatus.RUNNING
    pending_review: PendingReview | None = None
    control: RunControl | None = None
    task: asyncio.Task | None = None


@dataclass(frozen=True)
class TurnSnapshot:
    id: str
    session_id: str
    status: TurnStatus
    review: dict[str, Any] | None


@dataclass(frozen=True)
class ConversationStream:
    turn_id: str
    queue: asyncio.Queue
