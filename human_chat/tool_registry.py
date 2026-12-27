"""Live business tool registrations, policies and source availability."""

from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal

from human_chat.logging_config import get_logger


logger = get_logger(__name__)
INTERNAL_TOOL_NAMES = {
    "ask_user": "request user input",
    "search_tools": "search the business tool catalog",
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

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return self.tool.description


class ToolRegistry:
    def __init__(self, registrations=()):
        self._lock = Lock()
        self._registrations: list[RegisteredTool] = []
        self._by_name: dict[str, RegisteredTool] = {}
        self._pending_sources: set[str] = set()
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
                    self._registrations.append(entry)
        for entry, winner in duplicates:
            logger.warning("Skipping tool %r from %s (original %r): already registered by %s (original %r)",
                           entry.name, entry.source, entry.original_name or entry.name,
                           winner.source, winner.original_name or winner.name)
        return len(valid) - len(duplicates)

    def registrations(self) -> tuple[RegisteredTool, ...]:
        return self.registrations_since(0)

    def registrations_since(self, position: int) -> tuple[RegisteredTool, ...]:
        with self._lock:
            return tuple(self._registrations[position:])

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._by_name

    def mark_sources_pending(self, sources) -> None:
        with self._lock:
            self._pending_sources.update(sources)

    def clear_pending_source(self, source: str) -> None:
        with self._lock:
            self._pending_sources.discard(source)

    def availability(self, name: str, source: str) -> str:
        with self._lock:
            entry = self._by_name.get(name)
            if entry is not None and entry.source == source:
                return "ready"
            return "recovering" if source in self._pending_sources else "unavailable"

    def get_tool(self, name: str) -> Any:
        return self.get_registration(name).tool

    def get_registration(self, name: str) -> RegisteredTool:
        try:
            with self._lock:
                return self._by_name[name]
        except KeyError as exc:
            raise KeyError(f"未知工具：{name}") from exc
