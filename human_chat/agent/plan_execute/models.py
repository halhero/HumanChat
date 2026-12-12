"""Transient structured outputs of planning and replanning calls."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, StringConstraints

from human_chat.execution import PlanStep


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
