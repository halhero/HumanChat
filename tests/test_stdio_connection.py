"""Inspect SDK launch parameters and byte streams without starting a service."""

import json
import os
import sys
from pathlib import Path

import anyio
import mcp.client.stdio as stdio
import pytest

from human_chat.config import Settings
from human_chat.mcp_config import McpConfigError, McpServerConfig, resolve_mcp_connection
from human_chat.mcp_provider import McpAsyncBridge, McpStartup, McpToolProvider
from human_chat.mcp_stdio import McpLaunchError, stdio_connection
from human_chat.tool_registry import ToolRegistry
from tests.test_execution_calls import _call, _run


def test_local_setup_error_is_distinct_from_session_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    connection = dict(transport="stdio", command="missing", args=[], cwd=str(tmp_path))
    with pytest.raises(McpLaunchError, match="找不到"):
        with stdio_connection(connection):
            pytest.fail("invalid transport")
    with pytest.raises(OSError, match="after request"):
        with stdio_connection({**connection, "command": sys.executable}) as transport:
            temp = Path(transport["env"]["TEMP"])
            raise OSError("after request")
    assert not temp.exists()


def test_stdio_paths_are_relative_to_config_not_humanchat(tmp_path, monkeypatch):
    config = tmp_path / "config"
    config.mkdir()
    command = {"transport": "stdio", "command": "demo", "args": ["servers/demo.py"]}
    for start in (tmp_path, config):
        monkeypatch.chdir(start)
        for raw, expected in [(None, config), (".", config), ("..", tmp_path), (str(tmp_path), tmp_path)]:
            source = command if raw is None else {**command, "cwd": raw}
            server = McpServerConfig(connection=source)
            actual = resolve_mcp_connection("demo", server, config)
            assert actual == {**command, "cwd": str(expected)}
            assert server.connection == source
    with pytest.raises(McpConfigError, match="cwd"):
        resolve_mcp_connection("demo", McpServerConfig(connection={**command, "cwd": ""}), config)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows MCP SDK environment")
def test_stdio_discovery_retry_and_approved_calls_use_separate_connections(tmp_path, monkeypatch):
    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setenv("HC_TEST_PRIVATE", "not inherited")
    keys = {"APPDATA", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "PATH", "PATHEXT",
            "PROCESSOR_ARCHITECTURE", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "USERNAME", "USERPROFILE"}
    baseline = {name: os.environ[name] for name in keys if name in os.environ}
    starts, closed, calls = [], [], []

    class Pipe:
        def __init__(self, key):
            self.key = key
            self.stdin = self
            self.output, self.stdout = anyio.create_memory_object_stream(1)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            await self.stdout.aclose()

        async def aclose(self):
            await self.output.aclose()

        async def wait(self):
            closed.append(self.key)

        async def send(self, data):
            request = json.loads(data)
            if "id" not in request:
                return
            if request["method"] == "initialize":
                result = {"protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                          "serverInfo": {"name": self.key, "version": "1"}}
            elif request["method"] == "tools/list":
                result = {"tools": [{"name": "run", "description": "example", "inputSchema": {
                    "type": "object", "properties": {"item": {"type": "string"}}}}]}
            else:
                assert request["method"] == "tools/call"
                item = request["params"]["arguments"]["item"]
                calls.append((self.key, item))
                result = {"content": [], "structuredContent": {"item": item}}
            reply = {"jsonrpc": "2.0", "id": request["id"], "result": result}
            await self.output.send((json.dumps(reply) + "\n").encode())

    async def connect(command, args, env, errlog, cwd):
        assert Path(command) == Path(sys.executable).resolve()
        key, = args
        starts.append((key, str(cwd), env))
        if key == "retry" and sum(s[0] == key for s in starts) == 1:
            raise FileNotFoundError("simulated launch failure")
        return Pipe(key)

    monkeypatch.setattr(stdio, "_create_platform_compatible_process", connect)
    monkeypatch.setenv("PATH", str(tmp_path))
    baseline["PATH"] = str(tmp_path)
    base = {"transport": "stdio", "command": sys.executable}
    servers = {
        "docs": McpServerConfig(connection={**base, "args": ["docs"],
                                "env": {"USERNAME": "only-docs", "TOKEN": "${TEST_TOKEN}"}}),
        "retry": McpServerConfig(connection={**base, "args": ["retry"], "cwd": ".."}),
    }
    bridge = McpAsyncBridge()
    try:
        provider = McpToolProvider(Settings(mcp_config_path=config / "mcp.json"), bridge, concurrency=2, environment={"TEST_TOKEN": "explicit"})
        registry = ToolRegistry()
        bridge.run(provider.publish(registry, servers, McpStartup()), timeout=18, operation="stdio simulation")
        assert sorted(closed) == ["docs", "retry"]
        reviews = []

        def decide(request):
            reviews.append(request.tool_call_id)
            return "reject" if request.tool_call_id == "b" else "approve"

        replies, _ = _run(registry, tmp_path, [_call(i, "docs_run", item=i) for i in "abc"], decide)
        assert sorted(reviews) == list("abc") and sorted(calls) == [("docs", "a"), ("docs", "c")]
        assert replies["b"].status == "error"
        for key in ("a", "c"):
            assert json.loads(replies[key].content[0]["text"]) == {"item": key}
        assert sorted(closed) == ["docs"] * 3 + ["retry"]
        assert sorted(s[0] for s in starts) == ["docs"] * 3 + ["retry"] * 2
        assert len({env["TEMP"] for _, _, env in starts}) == len(starts)
        for key, cwd, env in starts:
            assert cwd == str(config if key == "docs" else tmp_path)
            assert not Path(env["TEMP"]).exists()
            expected = {**baseline, **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), env["TEMP"])}
            assert env == ({**expected, "USERNAME": "only-docs", "TOKEN": "explicit"} if key == "docs" else expected)
        assert os.environ.get("USERNAME") == baseline.get("USERNAME")
    finally:
        bridge.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows npm layout")
def test_only_npx_shim_selects_its_node_cli_without_shell(tmp_path, monkeypatch):
    import _winapi

    runtime = tmp_path / "node with spaces"
    npm = runtime / "node_modules/npm"
    cli = npm / "bin/npx-cli.js"
    cli.parent.mkdir(parents=True)
    cli.touch()
    (runtime / "node.exe").touch()
    (runtime / "npx.cmd").touch()
    (runtime / "other.cmd").touch()

    monkeypatch.setenv("PATH", str(tmp_path))
    connection = dict(transport="stdio", command="npx", args=["--offline", "a b", "x&y"],
                      env={"PATH": str(runtime)}, cwd=str(tmp_path))
    with stdio_connection(connection) as launch:
        assert launch["command"] == str(runtime / "node.exe")
        assert launch["args"] == [str(cli), "--offline", "a b", "x&y"]
        assert launch["cwd"] == str(tmp_path)
        assert connection["args"] == ["--offline", "a b", "x&y"]
    with stdio_connection({**connection, "command": "node.exe"}) as launch:
        assert launch["args"] == connection["args"]
    for name in ("other.cmd", "missing-npx"):
        with pytest.raises(McpLaunchError):
            with stdio_connection({**connection, "command": name}):
                pytest.fail("unexpected wrapper")
    # A file symlink requires a Windows privilege not available on every test host.
    outside = tmp_path / "external.exe"
    outside.touch()
    resolve = Path.resolve
    with monkeypatch.context() as patch:
        def redirected(path, **kwargs):
            return outside if path == runtime / "node.exe" else resolve(path, **kwargs)

        patch.setattr(Path, "resolve", redirected)
        with pytest.raises(McpLaunchError, match="链接"):
            with stdio_connection(connection):
                pytest.fail("redirected node executable")
    cli.unlink()
    with pytest.raises(McpLaunchError, match="npx-cli"):
        with stdio_connection(connection):
            pytest.fail("incomplete npm installation")

    other = tmp_path / "outside"
    other.mkdir()
    (other / cli.name).touch()
    cli.parent.rmdir()
    _winapi.CreateJunction(str(other), str(cli.parent))
    with pytest.raises(McpLaunchError, match="链接"):
        with stdio_connection(connection):
            pytest.fail("redirected npm CLI")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Python layout")
def test_stdio_uses_configured_python_not_humanchat_prefix(tmp_path):
    for base in ("other Python", "service/Scripts"):
        program = tmp_path / base / "python.exe"
        program.parent.mkdir(parents=True)
        program.touch()
        connection = dict(transport="stdio", command=str(program), args=["main.py"], cwd=str(tmp_path))
        with stdio_connection(connection) as launch:
            assert launch["command"] == str(program)
            assert launch["args"] == ["main.py"]
