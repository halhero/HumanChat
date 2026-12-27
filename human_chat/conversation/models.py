"""In-process turn models and expected conversation errors."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from langgraph.runtime import RunControl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

if TYPE_CHECKING:
    from human_chat.conversation.interactions import TurnInteractions
    from human_chat.session_workspace import WorkspaceError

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


class ReviewNotPending(ConversationError):
    def __init__(self) -> None:
        super().__init__("该审批项已不在待审批列表中")


@dataclass(frozen=True)
class ConversationEvent:
    type: str
    data: dict[str, Any]


class ReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal[
        "approve",
        "reject",
        "respond",
        "stop",
    ]
    message: str | None = None

    @field_validator("message")
    @classmethod
    def normalize_message(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def validate_required_message(self):
        if self.decision == "respond" and not self.message:
            raise ValueError(f"{self.decision} requires a non-empty message")
        return self


class ReviewItemDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    decision: Literal["approve", "reject", "unavailable"]


class ItemizedReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ReviewItemDecision] = Field(min_length=1)


@dataclass(frozen=True)
class PendingToolCall:
    id: str
    name: str
    source: str | None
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
    interactions: TurnInteractions | None = None
    control: RunControl | None = None
    task: asyncio.Task | None = None
    workspace_error: WorkspaceError | None = None

    def request_stop(self, reason: str, error: WorkspaceError | None = None) -> None:
        if self.status not in {TurnStatus.RUNNING, TurnStatus.CANCELLING}:
            return
        # A tool thread may already have signalled drain before its queued error arrives.
        if error is not None:
            self.workspace_error = error
        if self.status == TurnStatus.CANCELLING:
            return
        self.status = TurnStatus.CANCELLING
        self.control.request_drain(reason)
        self.close_interactions()

    def close_interactions(self) -> None:
        if self.interactions is not None:
            self.interactions.close()
            self.interactions = None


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
