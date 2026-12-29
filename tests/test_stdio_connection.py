"""Inspect SDK launch parameters and byte streams without starting a service."""

import json
import os
import subprocess
import sys
from pathlib import Path

import anyio
import mcp.client.stdio as stdio
import pytest

from human_chat.config import Settings
from human_chat.mcp_config import McpConfigError, McpServerConfig, resolve_mcp_connection
from human_chat.mcp_provider import McpAsyncBridge, McpToolProvider
from human_chat.mcp_stdio import sandboxed_connection
from human_chat.sandbox import SandboxError
from human_chat.tool_registry import ToolRegistry
from tests.test_execution_calls import _call, _run


def test_missing_mxc_never_hands_original_command_to_sdk(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    connection = dict(transport="stdio", command=sys.executable, args=["-V"], cwd=str(tmp_path))
    with pytest.raises(SandboxError, match="wxc-exec.exe"):
        with sandboxed_connection(Settings(), connection):
            pytest.fail("no transport may be exposed without MXC")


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
        assert Path(command).name == "wxc-exec.exe" and "TOKEN" not in env
        document = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        assert document["ui"] == {"disable": False, "clipboard": "none", "injection": False}
        assert document["processContainer"]["ui"]["isolation"] == "container"
        process = document["process"]
        assert "timeout" not in process and not process["inheritDefaultEnv"]
        assert document["network"] == {"egress": {"default": "allow"},
                                       "ingress": {"default": "deny", "hostLoopback": "deny"}}
        key = process["commandLine"].split()[-1]
        starts.append((key, process["cwd"], dict(v.split("=", 1) for v in process["env"])))
        if key == "retry" and sum(s[0] == key for s in starts) == 1:
            raise FileNotFoundError("simulated launch failure")
        return Pipe(key)

    monkeypatch.setattr(stdio, "_create_platform_compatible_process", connect)
    monkeypatch.setattr("human_chat.tool_permissions._known_folder", lambda _: None)
    launcher = tmp_path / "wxc-exec.exe"
    launcher.touch()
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
        bridge.run(provider.publish(registry, servers), timeout=18, operation="stdio simulation")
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

    from human_chat.tool_permissions import mcp_run_root

    runtime = tmp_path / "node with spaces"
    npm = runtime / "node_modules/npm"
    cli = npm / "bin/npx-cli.js"
    cli.parent.mkdir(parents=True)
    cli.touch()
    (runtime / "node.exe").touch()
    (runtime / "npx.cmd").touch()
    (runtime / "other.cmd").touch()
    (tmp_path / "wxc-exec.exe").touch()
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("human_chat.tool_permissions._known_folder", lambda _: None)
    connection = dict(transport="stdio", command="npx", args=["--offline", "a b", "x&y"],
                      env={"PATH": str(runtime)}, cwd=str(tmp_path))
    with sandboxed_connection(Settings(), connection) as launch:
        config = json.loads(Path(launch["args"][0]).read_text(encoding="utf-8"))
        assert config["process"]["commandLine"] == subprocess.list2cmdline(
            [str(runtime / "node.exe"), str(cli), *connection["args"]])
        fs = config["filesystem"]
        assert str(npm) in fs["readonlyPaths"] and str(runtime) not in fs["readonlyPaths"]
        assert str(tmp_path) not in fs["readonlyPaths"] and str(mcp_run_root()) in fs["deniedPaths"]
        assert "filesystem" not in config["processContainer"]

    # Only the backend's own npx installation can gain directory listing.
    with monkeypatch.context() as patch:
        (tmp_path / "npx.cmd").touch()
        with sandboxed_connection(Settings(), connection) as launch:
            config = json.loads(Path(launch["args"][0]).read_text(encoding="utf-8"))
            assert "filesystem" not in config["processContainer"]
        # A version manager can put a junction to this installation on PATH.
        default = tmp_path / "active-node"
        _winapi.CreateJunction(str(runtime), str(default))
        patch.setenv("PATH", os.pathsep.join([str(default), str(tmp_path)]))
        with sandboxed_connection(Settings(), connection) as launch:
            config = json.loads(Path(launch["args"][0]).read_text(encoding="utf-8"))
            assert config["processContainer"]["filesystem"]["enumeratePaths"] == [str(runtime)]
            assert config["filesystem"]["readonlyPaths"] == fs["readonlyPaths"]
            assert config["filesystem"]["readwritePaths"] == [str(Path(launch["args"][0]).parent / "tmp")]
        with sandboxed_connection(Settings(), {**connection, "command": "node.exe"}) as launch:
            config = json.loads(Path(launch["args"][0]).read_text(encoding="utf-8"))
            assert "filesystem" not in config["processContainer"]
    for name in ("other.cmd", "missing-npx"):
        with pytest.raises(SandboxError):
            with sandboxed_connection(Settings(), {**connection, "command": name}):
                pytest.fail("unexpected wrapper")
    # A file symlink requires a Windows privilege not available on every test host.
    outside = tmp_path / "external.exe"
    outside.touch()
    resolve = Path.resolve
    with monkeypatch.context() as patch:
        def redirected(path, **kwargs):
            return outside if path == runtime / "node.exe" else resolve(path, **kwargs)

        patch.setattr(Path, "resolve", redirected)
        with pytest.raises(SandboxError, match="链接"):
            with sandboxed_connection(Settings(), connection):
                pytest.fail("redirected node executable")
    cli.unlink()
    with pytest.raises(SandboxError, match="npx-cli"):
        with sandboxed_connection(Settings(), connection):
            pytest.fail("incomplete npm installation")

    other = tmp_path / "outside"
    other.mkdir()
    (other / cli.name).touch()
    cli.parent.rmdir()
    _winapi.CreateJunction(str(other), str(cli.parent))
    with pytest.raises(SandboxError, match="链接"):
        with sandboxed_connection(Settings(), connection):
            pytest.fail("redirected npm CLI")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Python layout")
@pytest.mark.parametrize("conda", [False, True])
def test_stdio_uses_configured_python_not_humanchat_prefix(tmp_path, monkeypatch, conda):
    import _winapi

    from human_chat.sandbox import mxc_config
    from human_chat.tool_permissions import PermissionDenied, mcp_run_root, stdio_policy

    base = tmp_path / "other Python"
    env = tmp_path / "service"
    (base / "Lib/encodings").mkdir(parents=True)
    (base / "Lib/encodings/__init__.py").touch()
    (base / "DLLs").mkdir()
    (base / "python313.dll").touch()
    (base / "python3-other.dll").mkdir()
    (base / "python.exe").touch()
    native = base / "Library/bin"
    native.mkdir(parents=True)
    libraries = [native / name for name in ("libssl-3-x64.dll", "libcrypto-3-x64.dll", "ffi.dll")]
    for library in libraries:
        library.touch()
    (native / "other.dll").touch()
    if conda:
        (base / "conda-meta").mkdir()
        (base / "conda-meta/history").touch()
    (env / "Scripts").mkdir(parents=True)
    (env / "Scripts/python.exe").touch()
    (env / "Lib").mkdir()
    (env / "pyvenv.cfg").write_text(f"home = {base}\n", encoding="utf-8")
    (mcp_run_root() / "probe/tmp").mkdir(parents=True)
    monkeypatch.setattr("human_chat.tool_permissions._known_folder", lambda _: None)
    for program in (base / "python.exe", env / "Scripts/python.exe"):
        policy = stdio_policy(Settings(), program, mcp_run_root() / "probe/tmp")
        container = mxc_config([str(program)], policy, tmp_path, {})["processContainer"]
        assert container["ui"]["isolation"] == "container"
        if program.is_relative_to(env):
            assert container["filesystem"]["enumeratePaths"] == [str(base)]
        elif conda:
            assert container["filesystem"]["enumeratePaths"] == [str(native)]
        else:
            assert "filesystem" not in container
        for path in (base / "python.exe", base / "python313.dll", base / "Lib", base / "DLLs"):
            assert policy.rule_for(path).access == "read"
        assert policy.rule_for(base / "unrelated").access == "none"
        for library in libraries:
            assert policy.rule_for(library).access == ("read" if conda else "none")
        assert policy.rule_for(native).access == policy.rule_for(native / "other.dll").access == "none"
        assert policy.rule_for(base / "python3-other.dll/private").access == "none"
        assert policy.rule_for(env / "Lib").access == ("read" if program.is_relative_to(env) else "none")

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (env / "Lib").rmdir()
    _winapi.CreateJunction(str(unrelated), str(env / "Lib"))
    with pytest.raises(PermissionDenied, match="链接"):
        stdio_policy(Settings(), env / "Scripts/python.exe", mcp_run_root() / "probe/tmp")
