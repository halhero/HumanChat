"""LangChain wiring for tools visible within a single executor invocation."""

import json
from dataclasses import asdict
from typing import Annotated, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ExtendedModelResponse
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command

from human_chat.context.budget import check_request_budget
from human_chat.tool_search import ToolSearch
from human_chat.tool_review import TOOL_UNAVAILABLE


DISCOVERY_PROMPT = """
可见工具足够就直接调用。缺少当前动作所需能力时，用 search_tools 查询具体动作和必要条件，读取结果后再使用候选。
没有命中不代表能力不存在；区分无命中、覆盖不完整和查询错误，据实判断还能完成什么，不虚构结果。
当前需要、参数已知且彼此独立的调用可以同批发出。若结果决定后续调用的参数或是否执行，先取得前置结果。
明显争用同一资源或重复外部操作时，先做必要的一项，再决定其余。需要等待用户回答时只发 ask_user。
""".strip()


def _merge_names(previous: list[str], added: list[str]) -> list[str]:
    return list(dict.fromkeys([*previous, *added]))


class DiscoveryState(AgentState):
    loaded_tool_names: Annotated[list[str], _merge_names]
    call_bindings: NotRequired[dict[str, dict]]


def make_search_tool(search: ToolSearch):
    @tool
    def search_tools(query: str, runtime: ToolRuntime[dict | None]) -> Command:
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
        check_request_budget(messages, [convert_to_openai_tool(t) for t in tools], self.settings,
                             response_format=request.response_format)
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
        entry = self.registry.get_registration(name)
        if entry.policy.requires_confirmation and not binding["requires_confirmation"]:
            return ToolMessage(content="旧调用未按当前策略审批，未执行。", name=name,
                               tool_call_id=request.tool_call["id"], status="error")
        return handler(request.override(tool=entry.tool))
