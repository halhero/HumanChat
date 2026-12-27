"""Discover declarations in the project's own preset package, once at startup."""

import ast
from collections.abc import Callable, Iterable, Mapping
from importlib import import_module
from pathlib import Path

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, tool

from human_chat import local_tools
from human_chat.local_tools import file_worker
from human_chat.logging_config import get_logger
from human_chat.powershell import PowerShell
from human_chat.sandbox import SandboxError
from human_chat.tool_registry import RegisteredTool, ToolPolicy
from human_chat.tool_schema import builtin_schema


logger = get_logger(__name__)
_TOOL_MODULES = {"langchain.tools", "langchain_core.tools"}


def _declarations(path: Path):
    # Follow direct imports in source order: a decorator's spelling alone
    # does not distinguish a LangChain tool from another library's decorator.
    decorators: set[str] = set()
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                binding = alias.asname or alias.name.split(".")[0]
                decorators.discard(binding)
                if (isinstance(node, ast.ImportFrom) and not node.level
                        and node.module in _TOOL_MODULES and alias.name == "tool"):
                    decorators.add(binding)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call):
                    if (len(decorator.args) != 1 or decorator.keywords
                            or not isinstance(decorator.args[0], ast.Constant)
                            or not isinstance(decorator.args[0].value, str)):
                        continue
                    decorator = decorator.func
                if isinstance(decorator, ast.Name) and decorator.id in decorators:
                    yield node.name
                    break
            decorators.discard(node.name)
        elif isinstance(node, ast.ClassDef):
            decorators.discard(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            decorators.difference_update(t.id for t in targets if isinstance(t, ast.Name))


def _local_policy(tool: BaseTool) -> ToolPolicy:
    fields = (tool.metadata or {}).get("humanchat_policy", {})
    if not isinstance(fields, Mapping):
        raise ValueError("humanchat_policy must be a mapping")
    for key, value in fields.items():
        if key != "requires_confirmation":
            raise ValueError(f"unknown humanchat_policy field {key!r}")
        if not isinstance(value, bool):
            raise ValueError(f"humanchat_policy.{key} must be a boolean")
    return ToolPolicy(**fields)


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
    return RegisteredTool(bound, "builtin", _local_policy(tool), execution_mode="sandbox",
                          model_schema=builtin_schema(bound))


def file_tools() -> list[StructuredTool]:
    reader = tool(file_worker.read)
    reader.metadata = {"humanchat_policy": {"requires_confirmation": False}}
    return [reader, tool(file_worker.write), tool(file_worker.edit)]


def shell_tool(interpreter: PowerShell) -> StructuredTool:
    return StructuredTool(
        name="shell",
        description=f"使用 PowerShell {interpreter.version} 在本次会话工作目录执行命令，按完整命令判断审批。",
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


def discover_local_tools() -> list[RegisteredTool]:
    entries = []
    for path in sorted(Path(local_tools.__file__).parent.glob("*.py")):
        if path.name == "__init__.py":
            continue
        declarations = list(_declarations(path))
        if not declarations:
            continue
        try:
            module = import_module(f"{local_tools.__name__}.{path.stem}")
        except ModuleNotFoundError as exc:
            logger.warning("Skipping %s: missing dependency %s: %s", path, exc.name, exc, exc_info=True)
            continue
        for name in declarations:
            tool = getattr(module, name)
            if not isinstance(tool, BaseTool):
                logger.warning("Skipping %s:%s: declaration did not produce a LangChain tool", path, name)
                continue
            try:
                policy = _local_policy(tool)
            except ValueError as exc:
                logger.warning("Skipping tool %r in %s: %s", tool.name, path, exc)
                continue
            entries.append(RegisteredTool(tool, "local_project", policy))
    return entries
