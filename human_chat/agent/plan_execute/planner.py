"""Plan against observed capabilities, revise future work and summarize actual steps."""

import json
from dataclasses import asdict, dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from human_chat.agent.plan_execute.models import (
    CapabilityQueries,
    ExecutionPlan,
    InitialPlanningResult,
    ReplanDecision,
    ReplanOutcome,
)
from human_chat.agent.plan_execute.prompts import CREATE_PLAN_PROMPT, REPLAN_PROMPT, SUMMARY_PLAN_PROMPT
from human_chat.agent.state import ChatState
from human_chat.config import Settings
from human_chat.context.request import assemble_plan_request
from human_chat.llm import non_reasoning_options
from human_chat.logging_config import get_logger
from human_chat.memory.service import MemoryService
from human_chat.messages import message_text
from human_chat.tool_registry import ToolRegistry
from human_chat.tool_search import ToolSearch

logger = get_logger(__name__)


def _tool_capabilities(registry: ToolRegistry) -> list[dict]:
    return [
        {
            "name": registration.name,
            "description": registration.description or "",
            "requires_confirmation": registration.policy.requires_confirmation,
        }
        for registration in registry.registrations()
    ]


@dataclass
class Planner:
    llm: BaseChatModel
    settings: Settings
    memory_service: MemoryService
    tool_search: ToolSearch
    tool_registry: ToolRegistry
    screen_instruction: str

    def _call(self, state: ChatState, prompt: str, payload: dict, schema):
        messages, diagnostics = assemble_plan_request(
            prompt, payload, state.memory_context, self.memory_service, [], self.settings,
        )
        if diagnostics:
            logger.info("Memory context diagnostics: %s", diagnostics)
        model = self.llm.with_structured_output(schema)
        return schema.model_validate(model.invoke(messages, **non_reasoning_options(self.settings)))

    def create_plan(self, state: ChatState):
        payload = {
            "resolved_request": state.resolved_request,
            "max_steps": self.settings.plan_initial_max_steps,
        }
        plan = self._call(state, CREATE_PLAN_PROMPT, payload, InitialPlanningResult).root
        hits = set()
        if isinstance(plan, CapabilityQueries):
            results = self.tool_search.search(plan.queries)
            hits = {candidate["name"] for result in results for candidate in result.candidates}
            payload["capability_results"] = [asdict(result) for result in results]
            plan = self._call(state, CREATE_PLAN_PROMPT, payload, ExecutionPlan)
        if len(plan.steps) > self.settings.plan_initial_max_steps:
            raise ValueError("planner returned more steps than plan_initial_max_steps")
        for step in plan.steps:
            step.suggested_tool_names = list(dict.fromkeys(
                name for name in step.suggested_tool_names if name in hits
            ))
        return {"remaining_steps": plan.steps}

    def replan(self, state: ChatState) -> ReplanOutcome:
        payload = {
            "resolved_request": state.resolved_request,
            "tool_capabilities": _tool_capabilities(self.tool_registry),
            "step_history": [record.model_dump() for record in state.step_history],
            "remaining_steps": [step.model_dump() for step in state.remaining_steps],
            "remaining_hard_budget": self.settings.plan_hard_execution_limit - len(state.step_history),
        }
        return self._call(state, REPLAN_PROMPT, payload, ReplanDecision).root

    def summarize_plan_result(self, state: ChatState):
        payload = {
            "resolved_request": state.resolved_request,
            "step_history": [record.model_dump() for record in state.step_history],
            "remaining_steps": [step.model_dump() for step in state.remaining_steps],
            "end_reason": state.plan_end_reason,
        }
        response = self.llm.invoke([
            SystemMessage(content=SUMMARY_PLAN_PROMPT + "\n" + self.screen_instruction),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
        ])
        return {"assistant_text": message_text(response)}
