"""Keep one model request's visible definitions, permissions and sources together."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import ToolMessage

from human_chat.context.budget import check_request_budget
from human_chat.tool_registry import RegisteredTool, ToolRegistry
from human_chat.tool_schema import FILE_ACCESS, FILE_TOOLS, NETWORK_ACCESS, model_schema


def _instructions(entries: dict[str, RegisteredTool], work_dir: Path) -> str:
    files = [name for name, entry in entries.items() if entry.source == "builtin" and name in FILE_TOOLS]
    shell = "shell" in entries and entries["shell"].source == "builtin"
    lines = [f"当前会话工作目录：{work_dir}"]
    if files or shell:
        lines.append(
            "以下权限仅适用于列出的内置工具。默认可读取当前系统用户可读的本地文件、列举可访问目录。"
            "禁止访问其他会话目录、HumanChat 内部配置和持久化数据、凭证路径及其他用户的私人目录。"
            "禁止项和系统账号权限不能通过授权突破。每次调用的独立临时目录可读写。"
            "禁止项以外的本地路径最高可按次申请读写，获批权限不延续到下次；无需扩权也可能需要操作审批。"
        )
    if files:
        lines.append(
            f"{'、'.join(files)}：默认只读，包括会话工作目录；不能联网。按目标和操作由程序核对权限。"
            "相对路径以工作目录为准。未指定保存位置时默认存到这里。指定其他位置时保留目标并使用完整绝对路径，"
            "位置不明确时用 ask_user 询问，不能改存默认目录。每次说明 purpose，写入和编辑须确认。"
        )
    if shell:
        lines.append(
            "shell：每次从会话工作目录启动，切换目录不影响下次。命令及子进程默认可读写会话工作目录，"
            "其他位置默认只读，默认断网。按命令判断操作审批。命令失败可能已部分生效，重试前先核实结果。"
            "已有权限足够时省略 permission_request；"
            "否则只申请本次最小必要范围，逐项说明目的。文件权限："
            + "、".join(f"{level} 为{meaning}" for level, meaning in FILE_ACCESS.items())
            + f"。联网获批后{NETWORK_ACCESS}。"
        )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ExecutionTools:
    entries: dict[str, RegisteredTool]
    schemas: list[dict]
    instructions: str


def prepare_execution_tools(registry: ToolRegistry, work_dir: Path) -> ExecutionTools:
    entries = {entry.name: entry for entry in registry.registrations()}
    return ExecutionTools(entries, [model_schema(entry) for entry in entries.values()],
                          _instructions(entries, work_dir))


def prepare_model_request(request, registry: ToolRegistry, settings):
    """Reuse the initial trimming inputs; only later model rounds see newly published tools."""
    context = request.runtime.context
    initial = context["initial_tools"]
    visible = initial
    messages = request.messages
    if isinstance(messages[-1], ToolMessage):
        visible = prepare_execution_tools(registry, context["work_dir"])
        if visible.instructions != initial.instructions:
            # Only the outgoing copy changes; the agent's history retains its initial prefix.
            system = messages[0]
            content = visible.instructions + system.content.removeprefix(initial.instructions)
            messages = [system.model_copy(update={"content": content}), *messages[1:]]
    prepared = request.override(messages=messages, tools=visible.schemas)
    check_model_budget(prepared, settings)
    return prepared, visible.entries


def check_model_budget(request, settings):
    inputs = ([request.system_message] if request.system_message else []) + request.messages
    check_request_budget(inputs, request.tools, settings, response_format=request.response_format)
