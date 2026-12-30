"""Live tool registrations and approval policies."""

from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

from human_chat.logging_config import get_logger


if TYPE_CHECKING:
    from human_chat.local_tools.file_ops import FileSpec
    from human_chat.local_tools.shell import ShellSpec

logger = get_logger(__name__)
INTERNAL_TOOL_NAMES = {
    "ask_user": "request user input",
    "StepResultSubmission": "submit the plan step result",
}


@dataclass(frozen=True)
class ToolPolicy:
    requires_confirmation: bool = True


@dataclass(frozen=True)
class RegisteredTool:
    tool: Any
    source: str
    policy: ToolPolicy = ToolPolicy()
    execution_mode: Literal["host", "sandbox", "mcp_stdio", "mcp_remote"] = "host"
    original_name: str | None = None
    model_schema: dict | None = None
    builtin: 'FileSpec | ShellSpec | None' = None

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return self.tool.description


class ToolRegistry:
    def __init__(self, registrations=()):
        self._lock = Lock()
        self._by_name: dict[str, RegisteredTool] = {}
        self.register_many(registrations)

    def register_many(self, registrations) -> int:
        valid = []
        for entry in registrations:
            name = entry.name
            if not name or not name.strip():
                reason = "empty name"
            elif name in INTERNAL_TOOL_NAMES and not (
                name == "ask_user" and entry.source == "builtin" and entry.execution_mode == "host"
            ):
                reason = f"reserved tool name: {INTERNAL_TOOL_NAMES[name]}"
            elif not entry.description or not entry.description.strip():
                reason = "empty description"
            else:
                valid.append(entry)
                continue
            logger.warning("Skipping tool %r from %s: %s", name, entry.source, reason)

        duplicates = []
        with self._lock:
            for entry in valid:
                name = entry.name
                if name in self._by_name:
                    duplicates.append((entry, self._by_name[name]))
                else:
                    self._by_name[name] = entry
        for entry, winner in duplicates:
            logger.warning("Skipping tool %r from %s (original %r): already registered by %s (original %r)",
                           entry.name, entry.source, entry.original_name or entry.name,
                           winner.source, winner.original_name or winner.name)
        return len(valid) - len(duplicates)

    def registrations(self) -> tuple[RegisteredTool, ...]:
        with self._lock:
            return tuple(self._by_name.values())

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._by_name

    def get_registration(self, name: str) -> RegisteredTool:
        try:
            with self._lock:
                return self._by_name[name]
        except KeyError as exc:
            raise KeyError(f"未知工具：{name}") from exc
