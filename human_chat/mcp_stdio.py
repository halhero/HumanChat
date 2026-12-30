"""Start each local MCP connection with its own SDK transport and temporary directory."""

import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from human_chat.tool_permissions import PermissionDenied, mcp_run_root, resolve_target


class McpLaunchError(RuntimeError):
    """Local setup failed before handing a transport to the SDK."""


def _service_command(command: str, args: list[str], cwd: Path, env: dict[str, str]):
    if os.path.dirname(command):
        command = str(resolve_target(command, cwd))
    executable = shutil.which(command, path=env.get("PATH"))
    if not executable:
        raise McpLaunchError(f"找不到本地 MCP 程序：{command}")
    program = resolve_target(executable).resolve(strict=True)
    if program.name.lower() == "npx.cmd":
        # Use npm's installed CLI, never cmd.exe or a command string.
        npm = program.parent / "node_modules/npm"
        cli = npm / "bin/npx-cli.js"
        node = program.with_name("node.exe")
        if not node.is_file() or not cli.is_file():
            raise McpLaunchError("npx 安装不完整：缺少同一安装目录的 node.exe 或 npm/bin/npx-cli.js")
        if cli.resolve(strict=True) != cli or node.resolve(strict=True) != node:
            raise McpLaunchError("无法限定 npx 或 Node 入口链接的范围")
        return node, [str(cli), *args]
    if program.suffix.lower() != ".exe" or not program.is_file():
        raise McpLaunchError("本地 MCP 需要可以直接启动的可执行程序")
    return program, list(args)


@contextmanager
def stdio_connection(connection: dict):
    from mcp.client.stdio import get_default_environment

    cwd = Path(connection["cwd"])
    if not cwd.is_dir():
        raise McpLaunchError(f"本地 MCP 启动目录不可用：{cwd}")
    env = get_default_environment()
    env.update({key.upper(): value for key, value in (connection.get("env") or {}).items()})
    try:
        program, args = _service_command(connection["command"], connection["args"], cwd, env)
        runs = mcp_run_root()
        runs.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=runs)
    except (OSError, PermissionDenied) as exc:
        raise McpLaunchError("无法准备本地 MCP 程序或临时目录") from exc

    # A session or cleanup failure does not imply the request was never sent.
    with temp as directory:
        env.update(dict.fromkeys(("TEMP", "TMP", "TMPDIR"), directory))
        yield {**connection, "command": str(program), "args": args, "cwd": str(cwd), "env": env}


async def discover_stdio_tools(connection, server_name, client_class):
    # The discovery transport's temporary directory is gone when a call is approved.
    async def call_in_new_session(request, _handler):
        with stdio_connection(connection) as transport:
            client = client_class({server_name: transport})
            async with client.session(server_name) as session:
                return await session.call_tool(request.name, request.args)

    with stdio_connection(connection) as transport:
        client = client_class({server_name: transport}, tool_interceptors=[call_in_new_session])
        return await client.get_tools(server_name=server_name)
