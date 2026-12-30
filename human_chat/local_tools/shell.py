"""PowerShell command preparation, model-visible grants and approval details."""

from copy import deepcopy
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator
from langchain_core.tools import StructuredTool
from langgraph.func import task

from human_chat.builtin_presets import BuiltinDefaults
from human_chat.local_tools.preparation import PreparedBuiltin, prepared_builtin, request_codec
from human_chat.powershell import PowerShell, read_only_command
from human_chat.tool_permissions import PermissionDenied, builtin_policy, permission_delta
from human_chat.tool_registry import ToolPolicy
from human_chat.tool_schema import FILE_ACCESS, NETWORK_ACCESS, PERMISSION_REQUEST, ModelFields, workspace_instructions


def shell_tool(interpreter: PowerShell) -> StructuredTool:
    description = f"使用 PowerShell {interpreter.version} 在本次会话工作目录执行命令，按完整命令判断审批。"
    if interpreter.version.startswith("5.1"):
        description += "当前目录映射为 HCWork:，向原生程序传递物理路径请使用 (Get-Location).ProviderPath。"
    return StructuredTool(
        name="shell",
        description=description,
        args_schema={"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    )


@task
def evaluate_shell_access(base, permissions):
    try:
        delta = permission_delta(base, permissions.get("filesystem", []), permissions.get("network", {}).get("reason"))
        return {"additional": request_codec.dump_python(delta, mode="json")}
    except PermissionDenied as exc:
        return {"error": str(exc)}


@dataclass(frozen=True)
class ShellSpec:
    interpreter: PowerShell
    defaults: BuiltinDefaults
    policy: ToolPolicy = ToolPolicy()
    fields: ModelFields = field(init=False)

    grant_scope = "requested"

    def __post_init__(self):
        permission = deepcopy(PERMISSION_REQUEST)
        if not self.defaults.allow_public_egress:
            del permission["properties"]["network"]
        fields = ModelFields(extra={"permission_request": permission}, required=(), hidden=(), descriptions={})
        object.__setattr__(self, "fields", fields)

    def instructions(self, entries):
        names = "、".join(e.name for e in entries)
        network = "默认可联网" if self.defaults.public_egress else "默认断网"
        fields = self.fields.extra["permission_request"]["properties"]
        return (
            f"{names}：每次从会话工作目录启动，切换目录不影响下次。命令及子进程{workspace_instructions(self.defaults)}，"
            f"{network}。按命令判断操作审批。命令失败可能已部分生效，重试前先核实结果。"
            "已有权限足够时省略 permission_request；否则只申请本次最小必要范围，逐项说明目的。文件权限："
            + "、".join(f"{level} 为{meaning}" for level, meaning in FILE_ACCESS.items())
            + (f"。联网获批后{NETWORK_ACCESS}。" if "network" in fields else "。")
        )

    def prepare(self, arguments, model_only, settings, work_dir, *, requires_confirmation) -> PreparedBuiltin:
        permissions = arguments.get("permission_request", {})
        if "permission_request" in arguments:
            if "permission_request" not in model_only:
                raise PermissionDenied("本次未提供 permission_request")
            error = next(Draft202012Validator(model_only["permission_request"]).iter_errors(permissions), None)
            if error:
                raise PermissionDenied(f"permission_request{error.json_path[1:]}：{error.message}")
        command = arguments["command"]
        if not isinstance(command, str) or not command.strip():
            raise PermissionDenied("command 必须是非空命令")
        confirmation = requires_confirmation and not read_only_command(command, work_dir)
        base = builtin_policy(settings, work_dir, defaults=self.defaults)
        return prepared_builtin(base, evaluate_shell_access(base, permissions).result(), confirmation, {})

    def review_rows(self, arguments, host_args, work_dir):
        return (("命令", arguments["command"]), ("工作目录", str(work_dir)), ("影响", "命令或脚本的具体行为尚未核实。"))

    def recheck_after_approval(self, plan):
        plan["additional"].recheck_targets(file_tool=self.grant_scope == "single_file")

    def bound_paths(self, plan, arguments):
        files = arguments.get("permission_request", {}).get("filesystem", ())
        return tuple((item["path"], item["access"]) for item in files)

    def execute(self, executor, arguments, policy, work_dir):
        return executor.execute_shell(self.interpreter, arguments["command"], policy, work_dir)
