"""Only this factory attaches trusted operations to model-facing tools."""

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool, tool

from human_chat.builtin_presets import BuiltinDefaults
from human_chat.config import Settings
from human_chat.local_tools import file_worker
from human_chat.local_tools.file_ops import FileSpec, file_specs
from human_chat.local_tools.shell import ShellSpec, select_powershell, shell_tool
from human_chat.sandbox import SandboxError, SandboxExecutor
from human_chat.tool_registry import RegisteredTool, ToolPolicy
from human_chat.tool_schema import builtin_schema


def _bind_sandbox_entry(declaration: StructuredTool, spec: FileSpec | ShellSpec,
                        executor: SandboxExecutor) -> RegisteredTool:
    def invoke(runtime: ToolRuntime, **arguments):
        record = runtime.state["tool_call_states"][runtime.tool_call_id]
        policy = record.get("effective_policy")
        if policy is None:
            return ToolMessage(content="缺少本次调用的生效权限，未执行。", status="error",
                               name=declaration.name, tool_call_id=runtime.tool_call_id)
        arguments.update(record["host_args"])
        try:
            return spec.execute(executor, arguments, policy, runtime.context["work_dir"])
        except SandboxError as exc:
            return ToolMessage(content=str(exc), status="error", name=declaration.name,
                               tool_call_id=runtime.tool_call_id)

    bound = declaration.model_copy(update={"func": invoke, "coroutine": None})
    return RegisteredTool(bound, "builtin", spec.policy, execution_mode="sandbox", builtin=spec,
                          model_schema=builtin_schema(bound, spec.fields))


def bind_builtin_tools(
    ask_user: StructuredTool, settings: Settings, executor: SandboxExecutor, *,
    file_defaults: BuiltinDefaults, shell_defaults: BuiltinDefaults,
) -> list[RegisteredTool]:
    entries = [RegisteredTool(ask_user, "builtin", ToolPolicy(requires_confirmation=False))]
    for spec in file_specs(file_defaults):
        declaration = tool(spec.worker)(file_worker.OPERATIONS[spec.worker])
        entries.append(_bind_sandbox_entry(declaration, spec, executor))
    interpreter = select_powershell(settings, executor, shell_defaults)
    if interpreter is not None:
        entries.append(_bind_sandbox_entry(shell_tool(interpreter), ShellSpec(interpreter, shell_defaults), executor))
    return entries
