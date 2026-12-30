"""Bind each call to the visible entry, prepare its review and isolate its execution copy."""

from copy import deepcopy
from typing import Annotated, NotRequired, TypedDict

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ExtendedModelResponse, PrivateStateAttr
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.types import Command

from human_chat.agent.model_response import checked_model_response
from human_chat.context.execution_tools import prepare_model_request
from human_chat.conversation.interactions import ApprovalRequest
from human_chat.local_tools.preparation import PreparedBuiltin
from human_chat.tool_permissions import PermissionDenied, PermissionPolicy, validate_bound_policy
from human_chat.tool_registry import ToolRegistry
from human_chat.tool_review import TOOL_UNAVAILABLE, grant_review_rows


class BoundCall(TypedDict):
    name: str
    arguments: dict
    source: str
    original_name: str | None
    execution_mode: str
    requires_confirmation: bool
    required: list[str]
    model_only: dict[str, dict]


class ReadyCall(TypedDict):
    bound: BoundCall
    plan: PreparedBuiltin | None


class ExecutionCall(TypedDict):
    effective_policy: PermissionPolicy
    host_args: dict[str, str]


class ExecutionState(AgentState):
    tool_call_states: NotRequired[Annotated[dict[str, BoundCall | ReadyCall | ExecutionCall], UntrackedValue, PrivateStateAttr]]


def _failure(call, reason):
    return ToolMessage(content=reason, status="error", name=call["name"], tool_call_id=call["id"])


def _bind_calls(response, entries, schemas):
    parameters = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
    records = {}
    for message in response.result:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            name = call["name"]
            if name not in parameters or name not in entries:
                continue
            entry = entries[name]
            params = parameters[name]
            owned = entry.builtin.fields.extra if entry.builtin else ()
            properties = params.get("properties", {})
            records[call["id"]] = BoundCall(
                name=name, arguments=deepcopy(call["args"]), source=entry.source,
                original_name=entry.original_name, execution_mode=entry.execution_mode,
                requires_confirmation=entry.policy.requires_confirmation, required=params.get("required", []),
                model_only={k: deepcopy(properties[k]) for k in owned if k in properties},
            )
    return records


def _prepare_call(entry, bound, work_dir, settings) -> ReadyCall:
    args = bound["arguments"]
    missing = [key for key in bound["required"] if key not in args]
    if missing:
        raise PermissionDenied("缺少必填参数：" + "、".join(missing))
    plan = None
    if entry.builtin is not None:
        plan = entry.builtin.prepare(args, bound["model_only"], settings, work_dir,
                                     requires_confirmation=bound["requires_confirmation"])
    return ReadyCall(bound=bound, plan=plan)


def _approval(call_id, entry, ready, work_dir):
    bound, plan = ready["bound"], ready["plan"]
    args = bound["arguments"]
    if plan is not None:
        delta = plan["additional"]
        if not (plan["operation_confirmation"] or delta.filesystem or delta.network_reason):
            return None
        details = entry.builtin.review_rows(args, plan["host_args"], work_dir)
        details += grant_review_rows(delta, entry.builtin.grant_scope)
    else:
        if bound["execution_mode"] not in {"mcp_stdio", "mcp_remote"} and not bound["requires_confirmation"]:
            return None
        details = (("服务", bound["source"].removeprefix("mcp:")), ("工具", bound["original_name"]),
                   ("参数", args), ("影响", "实际行为由第三方工具决定。"))
    return ApprovalRequest(call_id, f"确认执行 {entry.name}", details)


def _execution_copy(request, entry, ready, settings, work_dir):
    bound, plan = ready["bound"], ready["plan"]
    args = request.tool_call["args"].copy()
    for key in bound["model_only"]:
        args.pop(key, None)
    state = request.state
    if plan is not None:
        spec = entry.builtin
        current = validate_bound_policy(
            plan["base"], settings, work_dir, defaults=spec.defaults,
            paths=spec.bound_paths(plan, bound["arguments"]), additional=plan["additional"],
        )
        execution = ExecutionCall(effective_policy=plan["additional"].apply_to(current),
                                  host_args=plan["host_args"].copy())
        records = {**state["tool_call_states"], request.tool_call["id"]: execution}
        state = {**state, "tool_call_states": records}
    return request.override(tool=entry.tool, tool_call={**request.tool_call, "args": args}, state=state)


class ExecutorReview(AgentMiddleware):
    """One batch per model response. Wait only inside the individual tool threads."""

    state_schema = ExecutionState

    def __init__(self, registry: ToolRegistry, settings):
        self.registry = registry
        self.settings = settings

    def wrap_model_call(self, request, handler):
        prepared, entries = prepare_model_request(request, self.registry, self.settings)
        response, schemas = checked_model_response(prepared, handler, self.settings)
        records = _bind_calls(response, entries, schemas)
        return ExtendedModelResponse(response, Command(update={"tool_call_states": records}))

    def _entry(self, call, record):
        if (not record or call["name"] != record["name"] or call["args"] != record["arguments"]
                or call["name"] not in self.registry):
            return None
        entry = self.registry.get_registration(call["name"])
        if (entry.source, entry.original_name, entry.execution_mode) != (
            record["source"], record["original_name"], record["execution_mode"]
        ):
            return None
        if entry.execution_mode == "sandbox" and entry.builtin is None:
            return None
        return entry

    def after_model(self, state, runtime):
        messages = state["messages"]
        index = next(i for i in range(len(messages)-1, -1, -1) if isinstance(messages[i], AIMessage))
        completed = {m.tool_call_id for m in messages[index + 1:] if isinstance(m, ToolMessage)}
        records = state["tool_call_states"].copy()
        errors = []
        for call in messages[index].tool_calls:
            key = call["id"]
            if key in completed:
                continue
            record = records.get(key)
            entry = self._entry(call, record)
            if entry is None:
                errors.append(_failure(call, TOOL_UNAVAILABLE))
                continue
            try:
                records[key] = _prepare_call(entry, record, runtime.context["work_dir"], self.settings)
            except PermissionDenied as exc:
                errors.append(_failure(call, f"{exc}，本次调用未执行。"))
        return {"tool_call_states": records, "messages": errors}

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        ready = request.state["tool_call_states"].get(call["id"])
        entry = self._entry(call, ready["bound"] if ready else None)
        if entry is None:
            return _failure(call, TOOL_UNAVAILABLE)
        context = request.runtime.context
        review = _approval(call["id"], entry, ready, context["work_dir"])
        if review is not None:
            if "request_approval" not in context:
                return _failure(call, "无法请求审批，未执行。")
            decision = context["request_approval"](review)
            if decision != "approve":
                return _failure(call, "审批超时，未执行。" if decision == "timeout" else "用户拒绝，未执行。")
        try:
            if review is not None:
                if ready["plan"] is not None:
                    entry.builtin.recheck_after_approval(ready["plan"])
                entry = self._entry(call, ready["bound"])
                if entry is None:
                    return _failure(call, TOOL_UNAVAILABLE)
            execution = _execution_copy(request, entry, ready, self.settings, context["work_dir"])
        except PermissionDenied as exc:
            return _failure(call, f"{exc}，本次调用未执行。")
        finally:
            # A directory failure or stop during preparation takes precedence over a local error.
            context["check_start"](approved=review is not None)
        return handler(execution)
