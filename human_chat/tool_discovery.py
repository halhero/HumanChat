"""LangChain wiring for tools visible within a single executor invocation."""

import json
from dataclasses import asdict
from typing import Annotated, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, HumanInTheLoopMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.types import ExtendedModelResponse
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from human_chat.memory.request import check_request_budget
from human_chat.tool_search import ToolSearch
from human_chat.execution import StepResultSubmission
from human_chat.tool_review import TOOL_UNAVAILABLE


def _merge_names(previous: list[str], added: list[str]) -> list[str]:
    return list(dict.fromkeys([*previous, *added]))


class DiscoveryState(AgentState):
    loaded_tool_names: Annotated[list[str], _merge_names]
    call_bindings: NotRequired[dict[str, dict]]


def make_search_tool(search: ToolSearch):
    @tool
    def search_tools(query: str, runtime: ToolRuntime) -> Command:
        """Find business tools for a specific action and its necessary constraints."""
        result, = search.search([query])
        message = ToolMessage(content=json.dumps(asdict(result), ensure_ascii=False),
                              name="search_tools", tool_call_id=runtime.tool_call_id,
                              status="error" if result.error else "success")
        return Command(update={"messages": [message],
                               "loaded_tool_names": [c["name"] for c in result.candidates]})

    return search_tools


class ToolDiscovery(AgentMiddleware):
    state_schema = DiscoveryState

    def __init__(self, registry, settings):
        self.registry = registry
        self.settings = settings

    def wrap_model_call(self, request, handler):
        visible = {n: self.registry.get_registration(n) for n in request.state["loaded_tool_names"]
                   if n in self.registry}
        tools = [*request.tools, *(entry.tool for entry in visible.values())]
        messages = ([request.system_message] if request.system_message else []) + request.messages
        check_request_budget(messages, tools, self.settings)
        response = handler(request.override(tools=tools))
        # Bind only this model response's actual calls, before quota checks or an interrupt can replay.
        bindings = {call["id"]: {"source": entry.source, **asdict(entry.policy)}
                    for msg in response.result if isinstance(msg, AIMessage) for call in msg.tool_calls
                    if (entry := visible.get(call["name"])) is not None}
        return ExtendedModelResponse(response, Command(update={"call_bindings": bindings}))

    def wrap_tool_call(self, request, handler):
        if request.tool is not None:  # One of the two statically registered tools.
            return handler(request)
        name = request.tool_call["name"]
        binding = request.state.get("call_bindings", {}).get(request.tool_call["id"])
        if binding is None:
            return ToolMessage(content="该业务工具未加载，请按当前动作搜索工具。", name=name,
                               tool_call_id=request.tool_call["id"], status="error")
        if self.registry.availability(name, binding["source"]) != "ready":
            return ToolMessage(content=TOOL_UNAVAILABLE, name=name, tool_call_id=request.tool_call["id"], status="error")
        return handler(request.override(tool=self.registry.get_tool(name)))


class _BoundToolReview(HumanInTheLoopMiddleware):
    def _create_action_and_config(self, tool_call, config, state, runtime):
        action, review = super()._create_action_and_config(tool_call, config, state, runtime)
        binding = state.get("call_bindings", {}).get(tool_call["id"])
        if binding is not None:
            action.update(source=binding["source"], read_only=binding["read_only"])
        return action, review


class ExecutorReview(AgentMiddleware):
    def after_model(self, state, runtime):
        messages = state["messages"]
        index = next((i for i in range(len(messages)-1, -1, -1) if isinstance(messages[i], AIMessage)), None)
        if index is None:
            return None
        reply = messages[index]
        completed = {m.tool_call_id for m in messages[index + 1:] if isinstance(m, ToolMessage)}
        bindings = state.get("call_bindings", {})
        # Replay the old checkpoint's actual interrupt, even without a bindings channel.
        # New model responses always write that channel, including when it is empty.
        legacy_names = (runtime.context or {}).get("legacy_review_names", ()) if "call_bindings" not in state else ()
        policies = {}
        pending = []
        for call in reply.tool_calls:
            if call["id"] in completed:
                continue
            name = call["name"]
            if name == "ask_user":
                decisions = ["respond", "reject"]
            elif name in legacy_names:
                decisions = ["reject"]
            elif (binding := bindings.get(call["id"])) is not None and binding["requires_confirmation"]:
                decisions = ["approve", "reject"]
            else:
                continue
            policies[name] = {"allowed_decisions": decisions}
            pending.append(call)
        if not pending:
            return None
        # approve/reject/respond never edit the call. Only return the new tool results,
        # keeping the original AI message (including non-reviewed calls) intact.
        view = reply.model_copy(update={"tool_calls": pending})
        review = _BoundToolReview(interrupt_on=policies)
        update = review.after_model({**state, "messages": [view]}, runtime)
        return {"messages": update["messages"][1:]}


class StepToolLimit(ToolCallLimitMiddleware):
    def _matches_tool_filter(self, tool_call):
        # In ToolStrategy the final structured response is encoded as a tool call,
        # but the executor does not perform an external action to return its result.
        return tool_call["name"] != StepResultSubmission.__name__
