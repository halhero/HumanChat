from dataclasses import dataclass
from threading import Lock
from typing import Any, Protocol

from human_chat.logging_config import get_logger
from human_chat.tools import get_project_tools


logger = get_logger(__name__)


@dataclass(frozen=True)
class ToolPolicy:
    read_only: bool = True
    requires_confirmation: bool = False


@dataclass(frozen=True)
class RegisteredTool:
    tool: Any
    source: str
    policy: ToolPolicy = ToolPolicy()

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return self.tool.description


class ToolProvider(Protocol):
    def load_tools(self) -> list[RegisteredTool]:
        """Load tool registrations supplied by this provider."""


class LocalProjectToolProvider:
    source = "local_project"

    def load_tools(self) -> list[RegisteredTool]:
        tools = {tool.name: tool for tool in get_project_tools()}
        return [
            RegisteredTool(
                tool=tools["list_project_files"],
                source=self.source,
            ),
            RegisteredTool(
                tool=tools["read_project_file"],
                source=self.source,
            ),
            RegisteredTool(
                tool=tools["search_project_text"],
                source=self.source,
            ),
        ]


class ToolRegistry:
    def __init__(self, registrations=()):
        self._lock = Lock()
        self._registrations: list[RegisteredTool] = []
        self._by_name: dict[str, RegisteredTool] = {}
        self.register_many(registrations)

    def register_many(self, registrations) -> int:
        added = 0
        with self._lock:
            for entry in registrations:
                name = entry.name
                if not name or not name.strip():
                    reason = "empty name"
                elif name in {"ask_user", "search_tools"}:
                    reason = "reserved tool name"
                elif name in self._by_name:
                    reason = f"name already registered by {self._by_name[name].source}"
                elif not entry.description or not entry.description.strip():
                    reason = "empty description"
                else:
                    self._by_name[name] = entry
                    self._registrations.append(entry)
                    added += 1
                    continue
                logger.warning("Skipping tool %r from %s: %s", name, entry.source, reason)
        return added

    @classmethod
    def from_providers(cls, providers: list[ToolProvider]) -> "ToolRegistry":
        registrations = []
        for provider in providers:
            registrations.extend(provider.load_tools())
        return cls(registrations)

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

def create_tool_registry(
    providers: list[ToolProvider] | None = None,
) -> ToolRegistry:
    return ToolRegistry.from_providers(
        providers or [LocalProjectToolProvider()]
    )
