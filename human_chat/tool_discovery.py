"""LangChain wiring for tools visible within a single executor invocation."""

import json
from dataclasses import asdict
from typing import Annotated

from langchain.agents.middleware import AgentMiddleware, AgentState, HumanInTheLoopMiddleware, ToolCallLimitMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from human_chat.memory.request import check_request_budget
from human_chat.tool_search import ToolSearch
from human_chat.execution import StepResultSubmission


def _merge_names(previous: list[str], added: list[str]) -> list[str]:
    return list(dict.fromkeys([*previous, *added]))


class DiscoveryState(AgentState):
    loaded_tool_names: Annotated[list[str], _merge_names]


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
        tools = [*request.tools, *(self.registry.get_tool(n) for n in request.state["loaded_tool_names"])]
        messages = ([request.system_message] if request.system_message else []) + request.messages
        check_request_budget(messages, tools, self.settings)
        return handler(request.override(tools=tools))

    def wrap_tool_call(self, request, handler):
        if request.tool is not None:  # One of the two statically registered tools.
            return handler(request)
        name = request.tool_call["name"]
        if name not in request.state["loaded_tool_names"]:
            return ToolMessage(content="该业务工具未加载，请按当前动作搜索工具。", name=name,
                               tool_call_id=request.tool_call["id"], status="error")
        return handler(request.override(tool=self.registry.get_tool(name)))


class ExecutorReview(AgentMiddleware):
    def __init__(self, registry):
        self._registry = registry

    def after_model(self, state, runtime):
        messages = state["messages"]
        index = next((i for i in range(len(messages)-1, -1, -1) if isinstance(messages[i], AIMessage)), None)
        if index is None:
            return None
        reply = messages[index]
        completed = {m.tool_call_id for m in messages[index + 1:] if isinstance(m, ToolMessage)}
        visible = set(state["loaded_tool_names"])
        policies = {}
        pending = []
        for call in reply.tool_calls:
            if call["id"] in completed:
                continue
            name = call["name"]
            if name == "ask_user":
                decisions = ["respond", "reject"]
            elif name in visible and self._registry.get_registration(name).policy.requires_confirmation:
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
        review = HumanInTheLoopMiddleware(interrupt_on=policies)
        update = review.after_model({**state, "messages": [view]}, runtime)
        return {"messages": update["messages"][1:]}


class StepToolLimit(ToolCallLimitMiddleware):
    def _matches_tool_filter(self, tool_call):
        # In ToolStrategy the final structured response is encoded as a tool call,
        # but the executor does not perform an external action to return its result.
        return tool_call["name"] != StepResultSubmission.__name__
