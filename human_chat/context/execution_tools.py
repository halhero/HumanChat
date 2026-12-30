"""Keep one model request's visible definitions, permissions and sources together."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import ToolMessage

from human_chat.context.budget import check_request_budget
from human_chat.tool_registry import RegisteredTool, ToolRegistry
from human_chat.tool_schema import builtin_instructions, model_schema


@dataclass(frozen=True)
class ExecutionTools:
    entries: dict[str, RegisteredTool]
    schemas: list[dict]
    instructions: str


def prepare_execution_tools(registry: ToolRegistry, work_dir: Path) -> ExecutionTools:
    entries = {entry.name: entry for entry in registry.registrations()}
    return ExecutionTools(entries, [model_schema(entry) for entry in entries.values()],
                          builtin_instructions(entries.values(), work_dir))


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
