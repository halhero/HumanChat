"""Bind trusted built-in declarations to the per-call restricted executor."""

from collections.abc import Callable, Iterable

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool, tool

from human_chat.local_tools import file_worker
from human_chat.powershell import PowerShell
from human_chat.sandbox import SandboxError
from human_chat.tool_registry import RegisteredTool, ToolPolicy
from human_chat.tool_schema import builtin_schema


def _bind_sandbox_entry(tool: StructuredTool, execute: Callable) -> RegisteredTool:
    name = tool.name

    def invoke(runtime: ToolRuntime, **arguments):
        record = runtime.state["tool_call_states"][runtime.tool_call_id]
        policy = record.get("effective_policy")
        if policy is None:
            return ToolMessage(content="缺少本次调用的生效权限，未执行。", status="error",
                               name=name, tool_call_id=runtime.tool_call_id)
        if name != "shell":
            arguments["path"] = record["resolved_path"]
        if name == "write":
            arguments["write_operation"] = record["write_operation"]
        try:
            return execute(name, arguments, policy, runtime.context["work_dir"])
        except SandboxError as exc:
            return ToolMessage(content=str(exc), status="error", name=name, tool_call_id=runtime.tool_call_id)

    # Preserve the business schema, but never leave a direct async path to the host function.
    bound = tool.model_copy(update={"func": invoke, "coroutine": None})
    return RegisteredTool(bound, "builtin", ToolPolicy(requires_confirmation=name != "read"), execution_mode="sandbox",
                          model_schema=builtin_schema(bound))


def file_tools() -> list[StructuredTool]:
    return [tool(file_worker.read), tool(file_worker.write), tool(file_worker.edit)]


def shell_tool(interpreter: PowerShell) -> StructuredTool:
    description = f"使用 PowerShell {interpreter.version} 在本次会话工作目录执行命令，按完整命令判断审批。"
    if interpreter.version.startswith("5.1"):
        description += "当前目录映射为 HCWork:，向原生程序传递物理路径请使用 (Get-Location).ProviderPath。"
    return StructuredTool(
        name="shell",
        description=description,
        args_schema={"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        metadata={"supports_permission_request": True},
    )


def bind_builtin_tools(
    ask_user: StructuredTool, restricted: Iterable[StructuredTool], execute: Callable,
) -> list[RegisteredTool]:
    """Bind trusted declarations before publication, without starting a process."""
    return [
        RegisteredTool(ask_user, "builtin", ToolPolicy(requires_confirmation=False)),
        *(_bind_sandbox_entry(tool, execute) for tool in restricted),
    ]
