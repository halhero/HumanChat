"""Capture actual LangChain bindings without sending anything to a provider."""

import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langgraph.runtime import Runtime

import human_chat.context.budget as budget
import human_chat.tool_permissions as permissions
from human_chat.config import Settings
from human_chat.sandbox import mxc_config
from human_chat.context.execution_tools import prepare_execution_tools, prepare_model_request
from human_chat.context.request import assemble_plan_request, assemble_react_request
from human_chat.execution import StepResultSubmission
from human_chat.builtin_presets import AccessBand, build_builtin_presets
from tests.test_execution_calls import _registry as builtin_registry
from human_chat.tool_registry import RegisteredTool, ToolRegistry
from human_chat.agent.ask_user import ask_user


@tool
def external(purpose: str) -> str:
    """A remote tool with its own purpose parameter."""
    return purpose


def _registry(presets=None):
    entries = list(builtin_registry([], presets=presets).registrations())
    # Exercise lazy projection on a real declaration; keep the eager schema for comparison.
    read = entries[1]
    entries[1] = replace(read, model_schema=None)
    entries.extend(RegisteredTool(external.model_copy(update={"name": f"docs_{i}"}), "mcp:docs",
                                  original_name=str(i), execution_mode="mcp_remote") for i in range(4))
    return ToolRegistry(entries)


class _CaptureTools(AgentMiddleware):
    def __init__(self, registry, settings):
        self.registry, self.settings = registry, settings

    def wrap_model_call(self, request, handler):
        prepared, entries = prepare_model_request(request, self.registry, self.settings)
        assert list(entries) == [schema["function"]["name"] for schema in prepared.tools]
        return handler(prepared)


@pytest.mark.parametrize("strategy", ["react", "native", "tool"])
@pytest.mark.parametrize("network", [True, False])
def test_bound_tools_match_first_budget_and_visible_sources(monkeypatch, tmp_path, strategy, network):
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    files, shell = build_builtin_presets()
    if not network:
        docs = work / "Documents"
        docs.mkdir()
        monkeypatch.setattr(permissions, "_known_folder", lambda _: docs)
        shell = replace(shell, allow_public_egress=False, allow_win32k=False, documents=AccessBand("read", "read"))
    registry = _registry((files, shell))
    settings = SimpleNamespace(chat_context_tokens=32000, chat_output_tokens=1000)
    initial = prepare_execution_tools(registry, work)
    budgets, wire = [], []
    count = budget.payload_tokens

    def capture(payload):
        budgets.append(payload)
        return count(payload)

    monkeypatch.setattr(budget, "payload_tokens", capture)
    response_format = None if strategy == "react" else StepResultSubmission
    if response_format is None:
        messages, _ = assemble_react_request(initial.instructions + "react", [], [HumanMessage(content="test")],
                                             {}, None, initial.schemas, settings)
    else:
        messages, _ = assemble_plan_request(initial.instructions + "step", {"current_step": "test"},
                                            {}, None, initial.schemas, settings, response_format=response_format)
    registry.register_many([RegisteredTool(external, "mcp:late", original_name="external")])

    result = json.dumps({"status": "completed", "result": "ok"})

    def respond(request):
        wire.append(json.loads(request.content))
        message = {"role": "assistant", "content": "ok"}
        if strategy == "tool":
            message.update(content="", tool_calls=[{"type": "function", "id": "step", "function": {
                "name": "StepResultSubmission", "arguments": result}}])
        return httpx.Response(200, json={"model": "fixture", "choices": [{"index": 0, "message": message,
                              "finish_reason": "tool_calls" if strategy == "tool" else "stop"}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        llm = ChatOpenAI(model="qwen3.5-flash", api_key="unused", http_client=client, max_retries=0)
        if strategy == "native":
            # Simulate a provider accepting optional arguments. OpenAI parse() requires strict tools.
            def native(model, messages, **kwargs):
                wire.append(model._get_request_payload(messages, **kwargs))
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=result))])

            llm.profile = {"structured_output": True}
            monkeypatch.setattr(ChatOpenAI, "_generate", native)
        agent = create_agent(llm, tools=[ask_user], middleware=[_CaptureTools(registry, settings)],
                             response_format=response_format)
        output = agent.invoke({"messages": messages}, context={"initial_tools": initial, "work_dir": work})
    if response_format:
        assert output["structured_response"].result == "ok"
    [sent] = wire
    assert len(budgets) == (2 if strategy == "react" else 4)
    for trial in budgets:
        assert trial["messages"][0]["content"] == sent["messages"][0]["content"]
        assert trial["tools"][:len(initial.schemas)] == initial.schemas
        assert sum(s["function"]["name"] == "StepResultSubmission" for s in trial["tools"]) + int(
            "response_format" in trial) == int(bool(response_format))
    assert sent["tools"] == budgets[-1 if strategy != "native" else -2]["tools"]
    assert ("response_format" in sent) == (strategy == "native")
    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in sent["tools"]}
    assert "external" not in schemas and len(schemas) == len(sent["tools"]) == 9 + (strategy == "tool")
    assert set(schemas["ask_user"]["properties"]) == {"question"}
    for name, required, optional in [
        ("read", {"path", "purpose"}, {"offset", "limit"}),
        ("write", {"path", "content", "purpose"}, set()),
        ("edit", {"path", "old_text", "new_text", "purpose"}, set()),
    ]:
        assert set(schemas[name]["required"]) == required
        assert set(schemas[name]["properties"]) == required | optional
        assert "purpose" not in registry.get_registration(name).tool.args
    assert schemas["shell"]["required"] == ["command"]
    fields = schemas["shell"]["properties"]["permission_request"]["properties"]
    assert ("network" in fields) == network and "filesystem" in fields
    prefix = sent["messages"][0]["content"]
    assert ("文档目录默认只读，上限只读" in prefix) is (not network)
    configured = initial.entries["shell"].builtin.defaults
    policy = permissions.builtin_policy(Settings(), work, defaults=configured)
    config = mxc_config(["pwsh"], policy, work, {})
    assert config["ui"]["disable"] is (not network)
    assert config["network"]["egress"]["default"] == "deny"
    assert str(work) in config["filesystem"]["readwritePaths"]
    if not network:
        assert str(docs) in config["filesystem"]["readonlyPaths"]
    assert ("联网获批后" in prefix) == network and "默认断网" in prefix
    assert "permission_request" not in registry.get_registration("shell").tool.args
    assert set(schemas["docs_0"]["properties"]) == {"purpose"}
    assert sent["messages"][0]["content"].count(str(work)) == 1
    assert next(s for s in initial.schemas if s["function"]["name"] == "shell") is initial.entries["shell"].model_schema


def test_limits_use_larger_whole_estimate(monkeypatch):
    settings = SimpleNamespace(chat_context_tokens=1228, chat_output_tokens=1000)
    monkeypatch.setattr(budget, "payload_tokens", lambda p: 100 if "response_format" in p else 90)
    args = ([], [], settings)
    budget.check_request_budget(*args, response_format=StepResultSubmission)
    settings.chat_context_tokens -= 1
    budget.check_request_budget(*args, response_format=ToolStrategy(StepResultSubmission))
    for strategy in (ProviderStrategy(StepResultSubmission), StepResultSubmission):
        with pytest.raises(budget.RequestBudgetError):
            budget.check_request_budget(*args, response_format=strategy)


def test_initial_trimming_and_next_tool_result(tmp_path):
    registry = _registry()
    settings = SimpleNamespace(chat_context_tokens=32000, chat_output_tokens=1000)
    initial = prepare_execution_tools(registry, tmp_path)
    current = [HumanMessage(content="test")]
    history = [HumanMessage(content="previous " * 200), AIMessage(content="old answer")]
    messages, _ = assemble_react_request(initial.instructions, [], current, {}, None, initial.schemas, settings)
    # Separate assemblies get distinct message IDs. Leave room for those but not the old turn.
    settings.chat_context_tokens = 1128 + 64 + budget.payload_tokens({
        "messages": [m.model_dump(mode="json") for m in messages], "tools": initial.schemas})
    trimmed, diagnostics = assemble_react_request(initial.instructions, history, current, {}, None,
                                                  initial.schemas, settings)
    assert len(trimmed) == 2 and diagnostics == ["older_history_omitted_for_budget"]

    registry.register_many([RegisteredTool(external, "mcp:late", original_name="external")])
    runtime = Runtime(context={"initial_tools": initial, "work_dir": tmp_path})
    request = ModelRequest(model=None, messages=messages, runtime=runtime, state={"messages": messages})
    _, first = prepare_model_request(request, registry, settings)
    assert "external" not in first
    settings.chat_context_tokens = 1128 + budget.payload_tokens({
        "messages": [m.model_dump(mode="json") for m in messages], "tools": initial.schemas})
    assert _CaptureTools(registry, settings).wrap_model_call(request, lambda _: "sent") == "sent"
    settings.chat_context_tokens -= 1
    with pytest.raises(budget.RequestBudgetError):
        _CaptureTools(registry, settings).wrap_model_call(request, lambda _: pytest.fail("sent over limit"))
    settings.chat_context_tokens += 1000
    later = request.override(messages=[*messages, ToolMessage(content="ok", tool_call_id="a")])
    prepared, second = prepare_model_request(later, registry, settings)
    assert "external" in second and len(prepared.tools) == len(first) + 1
    body = "very large " * 3000
    result = ToolMessage(content=body, tool_call_id="a", artifact={"structuredContent": body})
    large = request.override(messages=[*messages, result])
    with pytest.raises(budget.RequestBudgetError):
        _CaptureTools(registry, settings).wrap_model_call(large, lambda _: pytest.fail("oversized input sent"))
    settings.chat_context_tokens = 1128 + budget.payload_tokens({
        "messages": [m.model_dump(mode="json", exclude={"artifact"}) for m in large.messages],
        "tools": prepared.tools,
    })
    assert prepare_model_request(large, registry, settings)[0].messages[-1].artifact == result.artifact


def test_updated_permissions_replace_the_prefix_only_on_the_next_request(tmp_path):
    full = _registry()
    registry = ToolRegistry([full.get_registration("ask_user")])
    initial = prepare_execution_tools(registry, tmp_path)
    settings = SimpleNamespace(chat_context_tokens=32000, chat_output_tokens=1000)
    messages, _ = assemble_plan_request(initial.instructions + "plan", {}, {}, None, initial.schemas, settings)
    assert "shell" not in messages[0].content
    registry.register_many([full.get_registration("shell")])
    runtime = Runtime(context={"initial_tools": initial, "work_dir": tmp_path})
    later = [*messages, ToolMessage(content="ok", tool_call_id="a")]
    request = ModelRequest(model=None, messages=later, runtime=runtime, state={"messages": later})
    prepared, entries = prepare_model_request(request, registry, settings)
    assert list(entries) == ["ask_user", "shell"]
    assert prepared.messages[0].content.count(str(tmp_path)) == 1
    assert "permission_request" in prepared.messages[0].content
    assert "permission_request" not in messages[0].content

def test_win32k_is_not_a_model_permission_group(tmp_path):
    registry = _registry()
    read = registry.get_registration("read")
    write = registry.get_registration("write")
    changed = replace(write.builtin, defaults=replace(write.builtin.defaults, allow_win32k=True))
    tools = prepare_execution_tools(ToolRegistry([read, replace(write, builtin=changed)]), tmp_path)
    assert "read、write：" in tools.instructions and tools.instructions.count("每次说明 purpose") == 1
