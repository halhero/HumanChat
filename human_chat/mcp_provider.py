"""把远程 MCP 工具适配为 HumanChat 的统一工具注册项。

LangChain MCP Adapter 原生提供异步工具，而当前 HumanChat 的 LangGraph ToolNode
执行路径以同步调用为主。本模块同时承担两项边界职责：

* 发现 MCP 工具，并转换成带来源和安全策略的 ``RegisteredTool``；
* 用一个受控后台事件循环为同步调用提供异步执行入口。

Graph 只依赖 ``ToolRegistry``，因此不会感知一个工具来自本地代码还是 MCP Server。
"""

import asyncio
import threading
from collections import Counter
from collections.abc import Awaitable
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import InjectedToolArg

from human_chat.logging_config import get_logger
from human_chat.mcp_config import (
    McpConfig,
    McpConfigError,
    McpPolicyConfig,
    McpServerConfig,
    resolve_mcp_connection,
)
from human_chat.tool_provider import RegisteredTool, ToolPolicy, ToolRegistry


logger = get_logger(__name__)

class McpDependencyError(RuntimeError):
    """启用了 MCP，但官方 LangChain MCP Adapter 依赖不可用。"""


class McpOperationTimeout(RuntimeError):
    """MCP 工具发现或调用超过了配置的最长等待时间。"""


class McpAsyncBridge:
    """在专用线程中运行长期存活的 asyncio 事件循环。

    ``MultiServerMCPClient`` 返回的工具以异步 coroutine 为真实执行入口。直接在
    每次同步调用中使用 ``asyncio.run`` 会反复创建事件循环，并可能破坏依赖事件
    循环生命周期的 MCP 传输资源。本桥接器为一个 ``open_tool_registry`` 生命周期
    只创建一个循环，所有发现和执行任务都提交到该循环。

    该对象拥有线程与事件循环，调用者必须执行 ``close``；项目通过
    ``open_tool_registry`` 的 ``finally`` 保证这一点。
    """

    def __init__(self):
        # Windows ProactorEventLoop 会在创建线程中管理进程级 signal wakeup fd。
        # 必须在实际拥有循环的后台线程创建它，不能先在主线程创建再移交。
        self._loop: asyncio.AbstractEventLoop
        self._startup_error: Exception | None = None
        self._ready = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run_event_loop,
            name="humanchat-mcp-event-loop",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            self._closed = True
            self._thread.join()
            raise RuntimeError("MCP 后台事件循环创建失败。") from self._startup_error

    def submit(self, coroutine):
        """Schedule work without making startup wait for its result."""
        if self._closed:
            coroutine.close()
            raise RuntimeError("MCP 异步桥接器已经关闭。")
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop)

    @contextmanager
    def background(self, coroutine):
        """Start without waiting; on exit wait for the actual loop task, not its cancelled proxy."""
        async def start():
            return asyncio.create_task(coroutine)

        async def cancel_and_join(task):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        started = self.submit(start())
        try:
            yield
        finally:
            self.submit(cancel_and_join(started.result())).result()

    def run(
        self,
        awaitable: Awaitable[Any],
        *,
        timeout: float,
        operation: str,
    ) -> Any:
        """在线程事件循环中执行 awaitable，并同步等待结果。

        参数：
            awaitable: 要提交到 MCP 后台事件循环的业务工具调用。
            timeout: 当前 Server 配置的单次工具调用超时。后台发现不在这里等待。
            operation: 面向日志和异常的操作名称，只用于说明“哪个操作超时”，
                不参与 MCP 请求。

        返回：
            异步任务完成后的真实结果。这个方法会阻塞当前同步线程，直到任务完成、
            抛出异常或达到 ``timeout``。

        异常：
            McpOperationTimeout: 达到超时时间后取消后台 Future，并提供操作上下文。
            RuntimeError: 桥接器已经关闭，不能再接收新任务。
        """

        future = self.submit(awaitable)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError as exc:
            future.cancel()
            raise McpOperationTimeout(
                f"{operation} 超时（{timeout:g} 秒）。"
            ) from exc

    def close(self) -> None:
        """幂等停止后台循环并等待线程退出。"""

        if self._closed:
            return
        self._closed = True
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()

    def _run_event_loop(self) -> None:
        """后台线程入口，并在停止时完整回收 asyncio 资源。"""

        try:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
        except Exception as exc:
            self._startup_error = exc
            self._ready.set()
            return
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            # run_forever 停止并不等于任务已回收。显式取消任务、关闭异步生成器和
            # 默认执行器，可以避免进程退出时遗留连接、线程或 ResourceWarning。
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.run_until_complete(self._loop.shutdown_default_executor())
            self._loop.close()


class McpToolProvider:
    """Discover each server independently on the bridge that owns its tools."""

    def __init__(self, configuration: McpConfig, config_directory: Path, bridge: McpAsyncBridge, *, environment):
        self._configuration = configuration
        self._config_directory = config_directory
        self._bridge = bridge
        self._environment = environment

    async def publish(self, registry: ToolRegistry):
        enabled = [(name, server) for name, server in self._configuration.servers.items() if server.enabled]
        try:
            client_class = _load_mcp_client_class()
        except McpDependencyError:
            logger.exception("MCP adapter unavailable; local tools remain available")
            for name, _ in enabled:
                registry.finish_discovery(f"mcp:{name}")
            return

        semaphore = asyncio.Semaphore(self._configuration.max_concurrent_server_discoveries)
        async def discover(name, server):
            try:
                await self._publish_server(name, server, registry, semaphore, client_class)
            finally:
                registry.finish_discovery(f"mcp:{name}")

        tasks = [asyncio.create_task(discover(n, s), name=f"mcp-discovery:{n}") for n, s in enabled]
        for task, result in zip(tasks, await asyncio.gather(*tasks, return_exceptions=True)):
            if isinstance(result, Exception):
                logger.error("Unhandled discovery failure in %s", task.get_name(), exc_info=result)

    async def _publish_server(self, name, server, registry, semaphore, client_class):
        try:
            connection = resolve_mcp_connection(name, server, self._config_directory,
                                                environment=self._environment)
        except McpConfigError:
            logger.exception("Invalid MCP connection configuration for %s", name)
            return

        for attempt in (1, 2):
            try:
                async with semaphore:
                    tools = await asyncio.wait_for(self._discover_tools(name, connection, client_class),
                                                   timeout=server.startup_timeout_seconds)
            except McpDependencyError:
                logger.exception("MCP dependency unavailable for %s", name)
                return
            except Exception:
                if attempt == 2:
                    logger.exception("MCP discovery failed twice: %s", name)
                    return
                logger.warning("MCP discovery failed for %s; retry in 10s", name, exc_info=True)
                await asyncio.sleep(10)
            else:
                break

        try:
            entries = self._register_server_tools(name, server, tools)
            added = registry.register_many(entries)
        except Exception:
            logger.exception("MCP registration failed for %s; no discovery retry", name)
            return
        logger.info("MCP server %s published %d new tools", name, added)

    def _register_server_tools(
        self,
        server_name: str,
        server: McpServerConfig,
        tools: list,
    ) -> list[RegisteredTool]:
        """把已经发现的一个 Server 工具转换为 HumanChat 注册项。

        此方法不执行网络 I/O。它应用 include/exclude、配置引用校验、
        同步调用入口和最终安全策略。
        """

        # Adapter 为避免跨 Server 重名，在暴露给模型的名称前添加 Server 前缀；
        # 用户配置仍使用 Server 原始工具名，所以校验和策略匹配前需要去掉前缀。
        named = []
        for tool in tools:
            try:
                original = self._original_tool_name(server_name, tool.name)
            except ValueError as exc:
                logger.warning("Skipping MCP tool %r from %s: %s", tool.name, server_name, exc)
                continue
            named.append((original, tool))
        counts = Counter(name for name, _ in named)
        self._validate_tool_references(server_name, server, set(counts))
        for original, count in counts.items():
            if count > 1:
                logger.warning("MCP %s: original name %r (registered name %s_%s) occurred %d times; "
                               "skipping all because the remote calls share the same address",
                               server_name, original, server_name, original, count)

        registrations = []
        for original_name, tool in named:
            if counts[original_name] > 1:
                continue
            if server.include_tools and original_name not in server.include_tools:
                logger.info("Skipping %s:%s: not included", server_name, original_name)
                continue
            if original_name in server.exclude_tools:
                logger.info("Skipping %s:%s: excluded", server_name, original_name)
                continue

            # tool_timeout_seconds 同样是配置字段。它会被同步入口捕获，之后这个
            # 工具每次被 ToolNode 调用时，都以该值限制最长执行时间。
            self._add_sync_entrypoint(
                tool,
                server_name,
                original_name,
                server.tool_timeout_seconds,
            )
            registrations.append(
                RegisteredTool(
                    tool=tool,
                    source=f"mcp:{server_name}",
                    policy=self._resolve_policy(server, original_name, tool),
                )
            )
        return registrations

    async def _discover_tools(
        self,
        server_name: str,
        connection: dict[str, Any],
        client_class,
    ):
        """使用官方 Adapter 连接一个 Server 并获取 LangChain 工具对象。"""

        client = client_class(
            {server_name: connection},
            # 先使用服务前缀区分工具。最终名仍可能冲突，由共享目录裁决。
            tool_name_prefix=True,
            # Server 返回的业务错误作为 ToolMessage 交还给模型处理，不让一次远程
            # 工具失败直接终止整轮 Graph。
            handle_tool_errors=True,
        )
        return await client.get_tools(server_name=server_name)

    def _add_sync_entrypoint(
        self,
        tool,
        server_name: str,
        original_name: str,
        timeout: float,
    ) -> None:
        """为仅支持异步调用的 MCP 工具补充受超时保护的同步入口。

        ``runtime`` 是 LangChain 注入参数，不应出现在模型生成的参数 Schema 中；
        ``InjectedToolArg`` 正是用于表达这个边界。这里直接复用 Adapter 创建的
        coroutine，避免重新实现 MCP 请求协议。参数 ``timeout`` 来自当前 Server 的
        ``tool_timeout_seconds``，作用于之后的每一次工具执行，而不是工具发现阶段。
        """

        coroutine = getattr(tool, "coroutine", None)
        if coroutine is None or getattr(tool, "func", None) is not None:
            return

        def invoke_sync(
            runtime: Annotated[object | None, InjectedToolArg()] = None,
            **arguments,
        ):
            return self._bridge.run(
                coroutine(runtime=runtime, **arguments),
                timeout=timeout,
                operation=f"MCP 工具 '{server_name}:{original_name}' 调用",
            )

        # StructuredTool 同时允许 func 和 coroutine。只填充缺失的 func，不覆盖
        # Adapter 未来可能提供的原生同步实现。
        tool.func = invoke_sync

    @staticmethod
    def _original_tool_name(server_name: str, prefixed_name: str) -> str:
        """从注册名称中移除当前 Server 前缀，并校验 Adapter 契约。"""

        prefix = f"{server_name}_"
        if not prefixed_name.startswith(prefix) or not prefixed_name[len(prefix):].strip():
            raise ValueError(
                f"MCP 工具未包含预期的 Server 前缀：{prefixed_name}"
            )
        return prefixed_name[len(prefix):]

    @staticmethod
    def _validate_tool_references(
        server_name: str,
        server: McpServerConfig,
        available_names: set[str],
    ) -> None:
        """确保过滤和策略配置没有引用 Server 实际不存在的工具。

        这里选择启动时失败，而不是静默忽略拼写错误，否则本应受限制的工具可能
        因策略名称写错而落入默认权限。
        """

        configured_names = (
            set(server.include_tools)
            | set(server.exclude_tools)
            | set(server.tool_policies)
        )
        missing = configured_names - available_names
        if missing:
            names = ", ".join(sorted(missing))
            raise RuntimeError(
                f"MCP Server '{server_name}' 的配置引用了不存在的工具：{names}"
            )

    @staticmethod
    def _resolve_policy(
        server: McpServerConfig,
        original_name: str,
        tool,
    ) -> ToolPolicy:
        """把多层安全信息折叠成注册表使用的最终策略。

        优先级从高到低为：单工具覆盖、Server 默认策略、MCP 工具只读注解、系统
        保守默认值。未知工具默认视为可写，并由此默认要求人工确认。
        """

        annotation_read_only = _read_only_hint(tool)
        default = server.default_policy
        override = server.tool_policies.get(original_name, McpPolicyConfig())

        read_only = _first_defined(
            override.read_only,
            default.read_only,
            annotation_read_only,
            False,
        )
        requires_confirmation = _first_defined(
            override.requires_confirmation,
            default.requires_confirmation,
            not read_only,
        )
        return ToolPolicy(
            read_only=read_only,
            requires_confirmation=requires_confirmation,
        )


def _read_only_hint(tool) -> bool | None:
    """兼容读取 MCP 生态中常见的两种只读注解键名。"""

    metadata = getattr(tool, "metadata", None) or {}
    for key in ("readOnlyHint", "read_only_hint"):
        value = metadata.get(key)
        if isinstance(value, bool):
            return value
    return None


def _first_defined(*values):
    """返回第一个非 None 值，用于实现策略的显式优先级。"""

    return next(value for value in values if value is not None)


def _load_mcp_client_class():
    """仅在 MCP 实际启用时加载官方 Adapter Client 类型。"""

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        raise McpDependencyError(
            "MCP 已启用，但未安装 langchain-mcp-adapters。"
        ) from exc
    return MultiServerMCPClient
