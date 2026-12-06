from dataclasses import dataclass
from threading import Lock
from typing import Any

from human_chat.logging_config import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class ToolPolicy:
    read_only: bool
    requires_confirmation: bool


@dataclass(frozen=True)
class RegisteredTool:
    tool: Any
    source: str
    policy: ToolPolicy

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
        self.register_many(registrations)

    def register_many(self, registrations) -> int:
        valid = []
        for entry in registrations:
            name = entry.name
            if not name or not name.strip():
                reason = "empty name"
            elif name in {"ask_user", "search_tools"}:
                reason = "reserved tool name"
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
                    duplicates.append((name, entry.source, self._by_name[name].source))
                else:
                    self._by_name[name] = entry
                    self._registrations.append(entry)
        for name, source, winner in duplicates:
            logger.warning("Skipping tool %r from %s: already registered by %s", name, source, winner)
        return len(valid) - len(duplicates)

    def registrations(self) -> tuple[RegisteredTool, ...]:
        return self.registrations_since(0)

    def registrations_since(self, position: int) -> tuple[RegisteredTool, ...]:
        with self._lock:
            return tuple(self._registrations[position:])

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._by_name

    def get_tool(self, name: str) -> Any:
        return self.get_registration(name).tool

    def get_registration(self, name: str) -> RegisteredTool:
        try:
            with self._lock:
                return self._by_name[name]
        except KeyError as exc:
            raise KeyError(f"未知工具：{name}") from exc
