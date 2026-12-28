"""Bind each call to the visible entry, prepare its review and isolate its execution copy."""

from copy import deepcopy
from pathlib import Path
from typing import Annotated, NotRequired, TypedDict

from jsonschema import Draft202012Validator
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ExtendedModelResponse, PrivateStateAttr
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.func import task
from langgraph.types import Command
from pydantic import TypeAdapter

from human_chat.agent.model_response import checked_model_response
from human_chat.context.execution_tools import prepare_model_request
from human_chat.conversation.interactions import ApprovalRequest
from human_chat.powershell import read_only_command
from human_chat.tool_permissions import (
    PermissionDenied, PermissionPolicy, PermissionRequest, builtin_policy, permission_delta, resolve_target,
)
from human_chat.tool_registry import ToolRegistry
from human_chat.tool_review import TOOL_UNAVAILABLE
from human_chat.tool_schema import FILE_ACCESS, FILE_TOOLS, NETWORK_ACCESS


class ToolCallState(TypedDict):
    name: str
    arguments: dict
    source: str
    original_name: str | None
    execution_mode: str
    requires_confirmation: bool
    required: list[str]
    permission_schema: NotRequired[dict]
    resolved_path: NotRequired[str]
    write_operation: NotRequired[str]
    base_policy: NotRequired[PermissionPolicy]
    additional: NotRequired[PermissionRequest]
    effective_policy: NotRequired[PermissionPolicy]


class ExecutionState(AgentState):
    tool_call_states: NotRequired[Annotated[dict[str, ToolCallState], UntrackedValue, PrivateStateAttr]]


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
            if name not in parameters:
                continue
            entry = entries[name]
            params = parameters[name]
            record = ToolCallState(name=name, arguments=deepcopy(call["args"]),
                                   source=entry.source, original_name=entry.original_name,
                                   execution_mode=entry.execution_mode, requires_confirmation=entry.policy.requires_confirmation,
                                   required=params.get("required", []))
            if entry.source == "builtin" and (entry.tool.metadata or {}).get("supports_permission_request"):
                record["permission_schema"] = params["properties"]["permission_request"]
            records[call["id"]] = record
    return records


# Task results also pass through the checkpoint serializer. Keep only plain data there.
_request_codec = TypeAdapter(PermissionRequest)


@task
def _evaluate_access(base, name, path, permissions):
    try:
        files = permissions.get("filesystem", [])
        if name in FILE_TOOLS:
            files = [{"path": path, "access": "read" if name == "read" else "read_write", "reason": name}]
        delta = permission_delta(base, files, permissions.get("network", {}).get("reason"))
        result = {"additional": _request_codec.dump_python(delta, mode="json")}
        if name == "edit" and not Path(path).is_file():
            raise PermissionDenied(f"编辑目标必须是已有文件：{path}")
        if name == "write":
            if Path(path).is_dir():
                raise PermissionDenied(f"不能将目录作为写入文件：{path}")
            result["write_operation"] = "overwrite" if Path(path).exists() else "create"
        return result
    except PermissionDenied as exc:
        return {"error": str(exc)}


def _prepare_call(record, args, work_dir, settings):
    missing = [field for field in record["required"] if field not in args]
    if missing:
        raise PermissionDenied("缺少必填参数：" + "、".join(missing))
    if record["execution_mode"] != "sandbox":
        return record

    permissions = {}
    if "permission_schema" in record and "permission_request" in args:
        permissions = args["permission_request"]
        error = next(Draft202012Validator(record["permission_schema"]).iter_errors(permissions), None)
        if error:
            raise PermissionDenied(f"permission_request{error.json_path[1:]}：{error.message}")

    name = record["name"]
    prepared = record.copy()
    if name in FILE_TOOLS:
        prepared["resolved_path"] = str(resolve_target(args["path"], work_dir))
    elif not isinstance(args["command"], str) or not args["command"].strip():
        raise PermissionDenied("command 必须是非空命令")
    else:
        prepared["requires_confirmation"] = not read_only_command(args["command"], work_dir)
    base = builtin_policy(settings, work_dir, shell=name == "shell")
    evaluation = _evaluate_access(base, name, prepared.get("resolved_path"), permissions).result()
    if "error" in evaluation:
        raise PermissionDenied(evaluation["error"])
    prepared["base_policy"] = base
    prepared["additional"] = _request_codec.validate_python(evaluation["additional"])
    if name == "write":
        prepared["write_operation"] = evaluation["write_operation"]
    return prepared


def _approval(call, record, work_dir):
    delta = record.get("additional")
    if (record["execution_mode"] not in {"mcp_stdio", "mcp_remote"}
            and not record["requires_confirmation"] and not (delta and (delta.filesystem or delta.network_reason))):
        return None
    name, args = call["name"], call["args"]
    if record["execution_mode"] != "sandbox":
        details = [("服务", record["source"].removeprefix("mcp:")), ("工具", record["original_name"]),
                   ("参数", args), ("影响", "实际行为由第三方工具决定。")]
    elif name == "shell":
        details = [("命令", args["command"]), ("工作目录", str(work_dir)), ("影响", "命令或脚本的具体行为尚未核实。")]
    else:
        details = [("目标路径", record["resolved_path"])]
        if name == "write":
            effect = "新建文件，不覆盖已有文件" if record["write_operation"] == "create" else "覆盖已有文件，原内容将被全部替换"
            details.append(("操作", effect))
        elif name == "edit":
            details.append(("修改内容", {k: v for k, v in args.items() if k not in {"purpose", "path"}}))
    if delta:
        for grant in delta.filesystem:
            scope = {"file": "该文件", "directory": "该目录及其子项", "new": "该新路径（若为目录则含其子项）"}
            target = scope[grant.scope] if name == "shell" else "仅该文件"
            details.append(("本次文件授权", f"{grant.path}，{target}，{FILE_ACCESS[grant.access]}"))
            if grant.exceptions:
                details.append(("保留独立限制", "、".join(map(str, grant.exceptions))))
            if name == "shell":
                details.append(("用途", "；".join(grant.reasons)))
        if delta.network_reason:
            details.extend([("本次联网", NETWORK_ACCESS + "。可读的本地资料也可能被发送到外部。"),
                            ("联网用途", delta.network_reason)])
    return ApprovalRequest(call["id"], f"确认执行 {name}", tuple(details))


def _execution_copy(request, entry, record):
    args = request.tool_call["args"].copy()
    if record["source"] == "builtin" and record["name"] in FILE_TOOLS:
        args.pop("purpose")
    if "permission_schema" in record:
        args.pop("permission_request", None)
    state = request.state
    if record["execution_mode"] == "sandbox":
        policy = record["additional"].apply_to(record["base_policy"])
        records = {**state["tool_call_states"], request.tool_call["id"]: {**record, "effective_policy": policy}}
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
            if self._entry(call, record) is None:
                errors.append(_failure(call, TOOL_UNAVAILABLE))
                continue
            try:
                records[key] = _prepare_call(record, call["args"], runtime.context["work_dir"], self.settings)
            except PermissionDenied as exc:
                errors.append(_failure(call, f"{exc}，本次调用未执行。"))
        return {"tool_call_states": records, "messages": errors}

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        record = request.state.get("tool_call_states", {}).get(call["id"])
        entry = self._entry(call, record)
        if entry is None:
            return _failure(call, TOOL_UNAVAILABLE)
        context = request.runtime.context
        review = _approval(call, record, context["work_dir"])
        if review is not None:
            if "request_approval" not in context:
                return _failure(call, "无法请求审批，未执行。")
            decision = context["request_approval"](review)
            if decision != "approve":
                return _failure(call, "审批超时，未执行。" if decision == "timeout" else "用户拒绝，未执行。")
        try:
            if review is not None and record["execution_mode"] == "sandbox":
                record["additional"].recheck_targets(file_tool=record["name"] in FILE_TOOLS)
            if review is not None:
                entry = self._entry(call, record)
                if entry is None:
                    return _failure(call, TOOL_UNAVAILABLE)
            execution = _execution_copy(request, entry, record)
        except PermissionDenied as exc:
            return _failure(call, f"{exc}，本次调用未执行。")
        finally:
            # A directory failure or stop during preparation takes precedence over a local error.
            context["check_start"](approved=review is not None)
        return handler(execution)
