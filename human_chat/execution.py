"""Stable import paths for checkpointed step records and execution state types."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ExecutionMode = Literal["react", "plan_execute"]
PlanEndReason = Literal[
    "completed",
    "planner_finished",
    "blocked",
    "hard_limit",
]


class PlanStep(BaseModel):
    """One ordered unit of work that a single step Agent must complete."""

    model_config = ConfigDict(extra="forbid")

    instruction: str
    success_criteria: str
    review_after: bool
    suggested_tool_names: list[str] = Field(default_factory=list)

    @field_validator("instruction", "success_criteria")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Plan step text must not be empty")
        return value


class StepResultSubmission(BaseModel):
    """Self-contained outcome returned by one plan-step Agent invocation."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "failed", "blocked"]
    result: str

    @field_validator("result")
    @classmethod
    def validate_result(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Step result must not be empty")
        return value


class StepExecutionRecord(BaseModel):
    """Immutable record of one real attempt to execute a plan step."""

    model_config = ConfigDict(extra="forbid")

    step: PlanStep
    result: StepResultSubmission

