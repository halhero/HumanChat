"""Execution-mode contracts, checkpointed plan records and step limits."""

from typing import Annotated, Literal

from langchain.agents.middleware import ToolCallLimitMiddleware
from pydantic import BaseModel, ConfigDict, Field, RootModel, StringConstraints, field_validator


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


class ExecutionPlan(BaseModel):
    """Initial ordered plan produced before step execution begins."""

    model_config = ConfigDict(extra="forbid")

    steps: list[PlanStep] = Field(min_length=1)


class CapabilityQueries(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = Field(min_length=1)


class InitialPlanningResult(RootModel[ExecutionPlan | CapabilityQueries]):
    """Either a linear plan or the capability queries needed to make one."""


class ContinuePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["continue"]


class RevisePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["revise"]
    remaining_steps: list[PlanStep] = Field(min_length=1)


class FinishPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["finish"]


ReplanOutcome = Annotated[
    ContinuePlan | RevisePlan | FinishPlan,
    Field(discriminator="outcome"),
]


class ReplanDecision(RootModel[ReplanOutcome]):
    """Mutually exclusive decision about the still-unexecuted plan."""


class StepToolLimit(ToolCallLimitMiddleware):
    def _matches_tool_filter(self, tool_call):
        # In ToolStrategy the final structured response is encoded as a tool call,
        # but the executor does not perform an external action to return its result.
        return tool_call["name"] != StepResultSubmission.__name__

