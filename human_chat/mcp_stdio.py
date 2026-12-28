"""One disposable MXC configuration per local MCP connection."""

import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp.client.stdio import get_default_environment

from human_chat.config import Settings
from human_chat.sandbox import SandboxError, mxc_config
from human_chat.tool_permissions import PermissionDenied, mcp_run_root, resolve_target, stdio_policy


def _service_command(command: str, args: list[str], cwd: Path, env: dict[str, str]):
    if os.path.dirname(command):
        command = str(resolve_target(command, cwd))
    executable = shutil.which(command, path=env.get("PATH"))
    if not executable:
        raise SandboxError(f"找不到本地 MCP 程序：{command}")
    program = resolve_target(executable).resolve(strict=True)
    if program.name.lower() == "npx.cmd":
        # Use npm's installed CLI, never cmd.exe or an argument-derived script grant.
        npm = program.parent / "node_modules/npm"
        cli = npm / "bin/npx-cli.js"
        node = program.with_name("node.exe")
        if not node.is_file() or not cli.is_file():
            raise SandboxError("npx 安装不完整：缺少同一安装目录的 node.exe 或 npm/bin/npx-cli.js")
        if cli.resolve(strict=True) != cli:
            raise SandboxError("无法限定 npx 入口链接的范围")
        return node, [str(cli), *args], npm
    if program.suffix.lower() != ".exe" or not program.is_file():
        raise SandboxError("本地 MCP 需要可由 MXC 直接启动的可执行程序")
    return program, args, None


@contextmanager
def sandboxed_connection(settings: Settings, connection: dict):
    """The SDK launches only wxc-exec. The original cwd and env belong to the service."""
    launcher = shutil.which("wxc-exec.exe") if os.name == "nt" else None
    if not launcher:
        raise SandboxError("本地 MCP 需要 Windows 和 wxc-exec.exe")
    cwd = Path(connection["cwd"])
    if not cwd.is_dir():
        raise SandboxError(f"本地 MCP 启动目录不可用：{cwd}")
    env = get_default_environment()
    env.update({key.upper(): value for key, value in (connection.get("env") or {}).items()})
    runs = mcp_run_root()
    runs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=runs) as directory:
        root = Path(directory)
        temp = root / "tmp"
        temp.mkdir()
        env.update(dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(temp)))
        try:
            program, args, npm = _service_command(connection["command"], connection["args"], cwd, env)
            policy = stdio_policy(settings, program, temp, npm=npm)
        except PermissionDenied as exc:
            raise SandboxError(str(exc)) from exc
        config = mxc_config([str(program), *args], policy, cwd, env)
        # Never place the launch document (including service env) inside the writable directory.
        config_path = root / "launch.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        yield {**connection, "command": launcher, "args": [str(config_path)], "cwd": None, "env": {}}


async def discover_stdio_tools(settings, connection, server_name, client_class):
    # Adapter tools normally reopen the discovery connection. Its launch file
    # no longer exists then, so dispatch through a fresh session for each call.
    async def call_in_new_container(request, _handler):
        with sandboxed_connection(settings, connection) as transport:
            client = client_class({server_name: transport})
            async with client.session(server_name) as session:
                return await session.call_tool(request.name, request.args)

    with sandboxed_connection(settings, connection) as transport:
        client = client_class({server_name: transport}, tool_interceptors=[call_in_new_container])
        return await client.get_tools(server_name=server_name)
