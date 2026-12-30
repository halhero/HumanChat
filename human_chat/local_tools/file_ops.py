"""File tool declarations, approval facts and the one-shot worker protocol."""

import json
import sys
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Literal

from langgraph.func import task

from human_chat.builtin_presets import BuiltinDefaults
from human_chat.local_tools import file_worker
from human_chat.local_tools.preparation import PreparedBuiltin, prepared_builtin, request_codec
from human_chat.sandbox import SandboxError
from human_chat.tool_permissions import PermissionDenied, builtin_policy, permission_delta, resolve_target
from human_chat.tool_registry import ToolPolicy
from human_chat.tool_schema import ModelFields, workspace_instructions


FILE_ENV_KEYS = ("SYSTEMROOT", "LOCALAPPDATA")
_active_paths: set[Path] = set()
_paths_lock = Lock()


@contextmanager
def _claim_target(path: Path):
    with _paths_lock:
        if path in _active_paths:
            raise SandboxError(f"目标文件正在被其他工具修改，本次操作未执行：{path}")
        _active_paths.add(path)
    try:
        yield
    finally:
        with _paths_lock:
            _active_paths.remove(path)


@task
def evaluate_file_access(base, path, access, worker, target_check, label):
    try:
        delta = permission_delta(base, [{"path": path, "access": access, "reason": worker}])
        result = {"additional": request_codec.dump_python(delta, mode="json")}
        target = Path(path)
        if target_check == "existing_file" and not target.is_file():
            raise PermissionDenied(f"{label}目标必须是已有文件：{path}")
        if target_check == "write_mode":
            if target.is_dir():
                raise PermissionDenied(f"不能将目录作为{label}文件：{path}")
            result["write_operation"] = "overwrite" if target.exists() else "create"
        return result
    except PermissionDenied as exc:
        return {"error": str(exc)}


def write_review_rows(arguments, host_args):
    effect = "新建文件，不覆盖已有文件" if host_args["write_operation"] == "create" else "覆盖已有文件，原内容将被全部替换"
    return (("操作", effect),)


def edit_review_rows(arguments, host_args):
    return (("修改内容", {k: v for k, v in arguments.items() if k not in {"purpose", "path"}}),)


@dataclass(frozen=True)
class FileSpec:
    worker: str
    label: str
    access: Literal["read", "read_write"]
    policy: ToolPolicy
    target_check: Literal["plain", "existing_file", "write_mode"]
    exclusive_target: bool
    may_modify: bool
    extra_review: Callable | None
    defaults: BuiltinDefaults
    fields: ModelFields = field(init=False)

    grant_scope = "single_file"

    def __post_init__(self):
        purpose = {"type": "string", "minLength": 1, "description": "本次文件操作的具体目的，不代表授权"}
        fields = ModelFields(
            extra={"purpose": purpose}, required=("purpose",),
            hidden=("write_operation",) if self.target_check == "write_mode" else (),
            descriptions={"path": "目标文件路径。相对路径从会话工作目录解析。用户指定其他位置时提供含目录和文件名的完整绝对路径。"},
        )
        object.__setattr__(self, "fields", fields)

    def instructions(self, entries):
        names = "、".join(e.name for e in entries)
        labels = "和".join(e.builtin.label for e in entries if e.policy.requires_confirmation)
        approval = f"，{labels}须确认" if labels else ""
        return (
            f"{names}：{workspace_instructions(self.defaults)}；不能联网。按目标和操作由程序核对权限。"
            "相对路径以工作目录为准。未指定保存位置时默认存到这里。指定其他位置时保留目标并使用完整绝对路径，"
            f"位置不明确时用 ask_user 询问，不能改存默认目录。每次说明 purpose{approval}。"
        )

    def prepare(self, arguments, model_only, settings, work_dir, *, requires_confirmation) -> PreparedBuiltin:
        path = str(resolve_target(arguments["path"], work_dir))
        base = builtin_policy(settings, work_dir, defaults=self.defaults)
        result = evaluate_file_access(base, path, self.access, self.worker, self.target_check, self.label).result()
        host = {"path": path}
        if "write_operation" in result:
            host["write_operation"] = result["write_operation"]
        return prepared_builtin(base, result, requires_confirmation, host)

    def review_rows(self, arguments, host_args, work_dir):
        extra = self.extra_review(arguments, host_args) if self.extra_review else ()
        return (("目标路径", host_args["path"]), *extra)

    def recheck_after_approval(self, plan):
        plan["additional"].recheck_targets(file_tool=self.grant_scope == "single_file")

    def bound_paths(self, plan, arguments):
        return ((plan["host_args"]["path"], self.access),)

    def execute(self, executor, arguments, policy, work_dir):
        with _claim_target(Path(arguments["path"])) if self.exclusive_target else nullcontext():
            payload = json.dumps({"tool_name": self.worker, "arguments": arguments}, ensure_ascii=False)
            command = [sys.executable, "-I", "-X", "utf8", file_worker.__file__]
            result = executor.run(command, policy, work_dir, stdin=payload.encode("utf-8"), env_keys=FILE_ENV_KEYS)
            return self._worker_result(result)

    def _worker_result(self, result):
        try:
            reply = json.loads(result.stdout)
        except (UnicodeDecodeError, json.JSONDecodeError):
            reply = None
        if isinstance(reply, dict):
            if reply.get("success") is True and result.returncode == 0 and isinstance(reply.get("data"), str):
                return reply["data"]
            if reply.get("success") is False and isinstance(reply.get("error"), dict):
                error = reply["error"]
                if error.get("message"):
                    raise SandboxError(f"{error['code']}：{error['message']}")
        reason = "无法确认读取内容。" if not self.may_modify else "无法确认文件是否已修改，请先检查文件内容。"
        raise SandboxError(f"文件程序未返回可靠结果（退出码 {result.returncode}），{reason}")


def file_specs(defaults: BuiltinDefaults) -> tuple[FileSpec, ...]:
    return (
        FileSpec("read", "读取", "read", ToolPolicy(requires_confirmation=False), "plain",
                 exclusive_target=False, may_modify=False, extra_review=None, defaults=defaults),
        FileSpec("write", "写入", "read_write", ToolPolicy(), "write_mode",
                 exclusive_target=True, may_modify=True, extra_review=write_review_rows, defaults=defaults),
        FileSpec("edit", "编辑", "read_write", ToolPolicy(), "existing_file",
                 exclusive_target=True, may_modify=True, extra_review=edit_review_rows, defaults=defaults),
    )
