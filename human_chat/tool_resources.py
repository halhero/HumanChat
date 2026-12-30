"""统一创建并管理本地工具与 MCP 工具注册表。"""

from contextlib import contextmanager
from typing import Iterator

from human_chat.agent.ask_user import ask_user
from human_chat.builtin_presets import build_builtin_presets
from human_chat.config import Settings
from human_chat.local_tool_discovery import bind_builtin_tools
from human_chat.logging_config import get_logger
from human_chat.mcp_config import load_mcp_config
from human_chat.mcp_provider import McpAsyncBridge, McpStartup, McpToolProvider
from human_chat.sandbox import SandboxExecutor
from human_chat.tool_registry import ToolRegistry


logger = get_logger(__name__)


@contextmanager
def open_tool_registry(settings: Settings, startup: McpStartup) -> Iterator[ToolRegistry]:
    """Publish local tools before scheduling any remote discovery."""
    executor = SandboxExecutor()
    file_defaults, shell_defaults = build_builtin_presets()
    registry = ToolRegistry(bind_builtin_tools(
        ask_user, settings, executor, file_defaults=file_defaults, shell_defaults=shell_defaults,
    ))
    if not settings.mcp_enabled:
        yield registry
        return

    configuration = load_mcp_config(settings.mcp_config_path)
    startup.configure(configuration.servers)
    enabled_mcp_servers = {name: server for name, server in configuration.servers.items() if server.enabled}
    if not enabled_mcp_servers:
        logger.warning("MCP is enabled but no MCP servers are enabled")
        yield registry
        return

    bridge = McpAsyncBridge()
    try:
        provider = McpToolProvider(settings, bridge,
                                   concurrency=configuration.max_concurrent_server_discoveries,
                                   environment=settings.mcp_environment())
        with bridge.background(provider.publish(registry, enabled_mcp_servers, startup)):
            yield registry
    finally:
        bridge.close()
