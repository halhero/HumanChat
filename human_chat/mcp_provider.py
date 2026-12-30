"""把远程 MCP 工具适配为 HumanChat 的统一工具注册项。

LangChain MCP Adapter 原生提供异步工具，而当前 HumanChat 的 LangGraph ToolNode
执行路径以同步调用为主。本模块同时承担两项边界职责：

* 发现 MCP 工具，并转换成带来源和安全策略的 ``RegisteredTool``；
* 用一个受控后台事件循环为同步调用提供异步执行入口。

Graph 只依赖 ``ToolRegistry``，因此不会感知一个工具来自本地代码还是 MCP Server。
"""

import asyncio
import hashlib
import json
import re
import threading
from collections import Counter
from collections.abc import Awaitable
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from typing import Annotated, Any

import anyio
import httpx
from jsonschema import SchemaError, ValidationError, validate
from pydantic import ValidationError as ResponseValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolArg

from human_chat.config import Settings
from human_chat.logging_config import get_logger
from human_chat.mcp_stdio import McpLaunchError, discover_stdio_tools
from human_chat.mcp_config import (
    McpServerConfig,
    resolve_mcp_connection,
)
from human_chat.tool_registry import INTERNAL_TOOL_NAMES, RegisteredTool, ToolPolicy, ToolRegistry


logger = get_logger(__name__)


def _registration_name(server: str, original: str) -> str:
    """Keep ordinary names stable; encode ambiguous identities before publication."""
    name = f"{server}_{original}"
    if ("_" not in server and "__" not in name and name not in INTERNAL_TOOL_NAMES
            and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)):
        return name
    identity = json.dumps([server, original], ensure_ascii=False, separators=(",", ":"))
    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    readable = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:46]
    return f"{readable}__{suffix}"


class McpDependencyError(RuntimeError):
    """启用了 MCP，但官方 LangChain MCP Adapter 依赖不可用。"""


class McpOperationTimeout(RuntimeError):
    """MCP 工具发现或调用超过了配置的最长等待时间。"""


def _merge_mcp_result(content, artifact):
    structured = artifact.get("structured_content") if artifact else None
    if structured is None:
        return content, artifact
    # Compare complete text blocks only, not a summary or a JSON fragment.
    encoded = json.dumps(structured, ensure_ascii=False, sort_keys=True)
    for block in content:
        if block["type"] != "text":
            continue
        try:
            value = json.loads(block["text"])
        except json.JSONDecodeError:
            continue
        if json.dumps(value, ensure_ascii=False, sort_keys=True) == encoded:
            return content, artifact
    return [*content, {"type": "text", "text": encoded}], artifact


def _transport_failure(error):
    from mcp.shared.exceptions import McpError

    if isinstance(error, McpLaunchError):
        return f"本地 MCP 启动失败，未执行：{error}"
    # The SDK opens transports inside AnyIO task groups. Do not treat an
    # unrelated programming error or a graph control signal as a tool result.
    if isinstance(error, ExceptionGroup):
        reasons = dict.fromkeys(_transport_failure(exc) for exc in error.exceptions)
        return "；".join(reasons)
    # ClientSession.initialize uses a plain RuntimeError for this handshake failure.
    if isinstance(error, RuntimeError) and str(error).startswith("Unsupported protocol version from the server:"):
        return "MCP 初始化失败，服务协议版本不受支持，未发出业务请求。"
    if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout, ConnectionRefusedError)):
        # A new SDK session may fetch tools/list after tools/call has succeeded.
        reason = "MCP 连接失败"
    elif isinstance(error, ResponseValidationError):
        reason = "MCP 返回数据格式无效"
    elif isinstance(error, RuntimeError) and (
        str(error).startswith(("Invalid structured content returned by tool ", "Invalid schema for tool ",
                               "AudioContent conversion to LangChain content blocks"))
        or str(error).endswith("has an output schema but did not return structured content")
    ):
        reason = "MCP 返回内容无法校验或转换"
    elif isinstance(error, (McpOperationTimeout, httpx.TimeoutException, TimeoutError)):
        reason = "等待 MCP 响应超时"
    elif isinstance(error, McpError):
        reason = f"MCP 服务报告错误：{error.error.message}"
    elif isinstance(error, httpx.HTTPStatusError):
        reason = f"MCP 服务返回 HTTP {error.response.status_code}"
    elif isinstance(error, (httpx.HTTPError, anyio.EndOfStream, anyio.BrokenResourceError,
                            anyio.ClosedResourceError, OSError, EOFError)):
        reason = f"MCP 通信失败（{type(error).__name__}）"
    else:
        raise error
    return f"{reason}，执行结果未知，请先核实操作是否已生效。"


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
                # A timed-out request may already be awaiting its client's __aexit__.
                # Cancelling it twice interrupts that cleanup instead of joining it.
                if not task.cancelling():
                    task.cancel()
            if pending:
                self._loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.run_until_complete(self._loop.shutdown_default_executor())
            self._loop.close()


class McpStartup:
    """One application's discovery outcomes, independent of tool availability."""

    def __init__(self):
        self._lock = threading.Lock()
        self._enabled = False
        self._services = {}

    def configure(self, servers: dict[str, McpServerConfig]):
        rows = {name: ("starting" if server.enabled else "disabled", None)
                for name, server in servers.items()}
        with self._lock:
            self._enabled = True
            self._services = rows

    def finish(self, name: str, reason: str | None = None):
        with self._lock:
            self._services[name] = ("failed" if reason else "success", reason)

    def snapshot(self):
        with self._lock:
            return {"enabled": self._enabled, "services": [
                {"name": name, "status": status, "reason": reason}
                for name, (status, reason) in self._services.items()
            ]}


class McpToolProvider:
    """Discover each server independently on the bridge that owns its tools."""

    def __init__(self, settings: Settings, bridge: McpAsyncBridge, *, concurrency: int, environment):
        self._concurrency = concurrency
        self._settings = settings
        self._bridge = bridge
        self._environment = environment

    async def publish(self, registry: ToolRegistry, enabled_servers: dict[str, McpServerConfig], startup: McpStartup):
        try:
            client_class = _load_mcp_client_class()
        except McpDependencyError:
            for name in enabled_servers:
                startup.finish(name, "MCP 适配器不可用")
            logger.error("MCP adapter unavailable; local tools remain available")
            return

        semaphore = asyncio.Semaphore(self._concurrency)
        tasks = [
            asyncio.create_task(self._publish_server(name, server, registry, semaphore, client_class, startup),
                                name=f"mcp-discovery:{name}")
            for name, server in enabled_servers.items()
        ]
        for task, result in zip(tasks, await asyncio.gather(*tasks, return_exceptions=True)):
            if isinstance(result, Exception):
                logger.error("Unhandled discovery failure in %s", task.get_name())

    async def _publish_server(self, name, server, registry, semaphore, client_class, startup):
        reason = "连接配置无法解析"
        try:
            connection = resolve_mcp_connection(name, server, self._settings.mcp_config_path.parent,
                                                environment=self._environment)
            reason = "工具发现失败"
            for attempt in (1, 2):
                try:
                    async with semaphore:
                        tools = await asyncio.wait_for(self._discover_tools(name, connection, client_class),
                                                       timeout=server.startup_timeout_seconds)
                    break
                except McpDependencyError:
                    reason = "MCP 依赖不可用"
                    raise
                except Exception as exc:
                    if attempt == 2:
                        if isinstance(exc, TimeoutError):
                            reason = "连接超时"
                        raise
                    logger.warning("MCP discovery failed for %s; retry in 10s", name)
                    await asyncio.sleep(10)

            reason = "工具注册失败"
            entries = self._build_registrations(name, server, tools)
            added = registry.register_many(entries)
        except Exception:
            # Never expose exceptions carrying server output, arguments or credentials.
            startup.finish(name, reason)
            logger.error("MCP startup failed for %s: %s", name, reason)
            return
        startup.finish(name)
        logger.info("MCP server %s published %d new tools", name, added)

    def _build_registrations(
        self,
        server_name: str,
        server: McpServerConfig,
        tools: list,
    ) -> list[RegisteredTool]:
        """把已经发现的一个 Server 工具转换为 HumanChat 注册项。

        此方法不执行网络 I/O。它应用 include/exclude、配置引用校验、
        同步调用入口和最终安全策略。
        """

        counts = Counter(tool.name for tool in tools)
        self._validate_tool_references(server_name, server, set(counts))
        for original, count in counts.items():
            if count > 1:
                logger.warning("MCP %s: original name %r (registered name %s) occurred %d times; "
                               "skipping all because the remote calls share the same address",
                               server_name, original, _registration_name(server_name, original), count)

        registrations = []
        mode = "mcp_stdio" if server.connection["transport"].strip().lower() == "stdio" else "mcp_remote"
        for tool in tools:
            original_name = tool.name
            if not original_name.strip():
                logger.warning("Skipping MCP tool from %s: empty original name", server_name)
                continue
            if counts[original_name] > 1:
                continue
            if server.include_tools and original_name not in server.include_tools:
                logger.info("Skipping %s:%s: not included", server_name, original_name)
                continue
            if original_name in server.exclude_tools:
                logger.info("Skipping %s:%s: excluded", server_name, original_name)
                continue

            schema = tool.args_schema
            fields = schema.get("properties", {}) if isinstance(schema, dict) else schema.model_fields
            conflicts = {"runtime", "config", "run_manager"}.intersection(fields)
            if conflicts:
                logger.warning("Skipping MCP %s:%s: top-level parameters %s conflict with framework injection",
                               server_name, original_name, ", ".join(sorted(conflicts)))
                continue

            # The adapter's coroutine still addresses the original MCP name.
            tool = tool.model_copy(update={"name": _registration_name(server_name, original_name)})
            # tool_timeout_seconds 同样是配置字段。它会被同步入口捕获，之后这个
            # 工具每次被 ToolNode 调用时，都以该值限制最长执行时间。
            self._add_sync_entrypoint(
                tool,
                server_name,
                original_name,
                server.tool_timeout_seconds,
                local=mode == "mcp_stdio",
            )
            registrations.append(
                RegisteredTool(
                    tool=tool,
                    source=f"mcp:{server_name}",
                    original_name=original_name,
                    execution_mode=mode,
                    # Neither a service override nor readOnlyHint authorizes an MCP call.
                    policy=ToolPolicy(requires_confirmation=True),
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

        if connection["transport"] == "stdio":
            return await discover_stdio_tools(connection, server_name, client_class)

        client = client_class(
            {server_name: connection},
            # Keep the wire name until filtering and validation are complete.
            tool_name_prefix=False,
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
        *,
        local: bool,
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

        from mcp.shared.exceptions import McpError

        registered_name = tool.name

        def invoke_sync(
            runtime: Annotated[object | None, InjectedToolArg()] = None,
            **arguments,
        ):
            # Unlike Pydantic tools, StructuredTool forwards dict-schema arguments
            # unchanged. Resolve only local schema references, never fetch remote URLs.
            if isinstance(tool.args_schema, dict):
                try:
                    validate(arguments, tool.args_schema, registry=Registry())
                except (ValidationError, SchemaError, Unresolvable) as exc:
                    if runtime is None:
                        raise
                    field = exc.json_path if isinstance(exc, ValidationError) else "schema"
                    return ToolMessage(
                        content=f"MCP 参数不符合工具定义（{field}），未执行。", status="error",
                        name=registered_name, tool_call_id=runtime.tool_call_id,
                    ), None
            try:
                call = coroutine(runtime=runtime, **arguments)
                if local:
                    # Cancel in the owning loop, waiting for stdio shutdown before returning.
                    result = self._bridge.submit(asyncio.wait_for(call, timeout)).result()
                else:
                    result = self._bridge.run(call, timeout=timeout,
                                              operation=f"MCP 工具 '{server_name}:{original_name}' 调用")
            except (ExceptionGroup, McpError, RuntimeError, ResponseValidationError,
                    httpx.HTTPError, OSError, EOFError,
                    anyio.EndOfStream, anyio.BrokenResourceError, anyio.ClosedResourceError) as exc:
                if runtime is None:  # Direct invocation outside ToolNode has no call ID.
                    raise
                return ToolMessage(
                    content=_transport_failure(exc), status="error", name=registered_name,
                    tool_call_id=runtime.tool_call_id,
                ), None
            return _merge_mcp_result(*result)

        # StructuredTool 同时允许 func 和 coroutine。只填充缺失的 func，不覆盖
        # Adapter 未来可能提供的原生同步实现。
        tool.func = invoke_sync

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


def _load_mcp_client_class():
    """仅在 MCP 实际启用时加载官方 Adapter Client 类型。"""

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        raise McpDependencyError(
            "MCP 已启用，但未安装 langchain-mcp-adapters。"
        ) from exc
    return MultiServerMCPClient
