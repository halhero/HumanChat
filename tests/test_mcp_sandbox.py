"""Real Windows launcher and MCP protocol, with synthetic known folders and no user data."""

import asyncio
import ctypes
import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import human_chat.tool_permissions as permissions
from human_chat.config import Settings
from human_chat.mcp_config import McpServerConfig, resolve_mcp_connection
from human_chat.mcp_provider import McpAsyncBridge, McpToolProvider
from human_chat.mcp_stdio import sandboxed_connection
from human_chat.sandbox import SandboxError, _filesystem, mxc_config
from human_chat.session_workspace import workspace_path
from human_chat.tool_registry import ToolRegistry
from tests.test_execution_calls import _call, _run


pytestmark = pytest.mark.skipif(sys.platform != "win32" or not shutil.which("wxc-exec.exe"),
                                 reason="requires Windows and signed MXC on PATH")


# MXC derives the child's package TEMP from LOCALAPPDATA. Only the peer needs
# the OS value; conftest still redirects all HumanChat workspaces and run roots.
WINDOWS_LOCAL = os.environ.get("LOCALAPPDATA")

LOOPBACK_PROBE = """
def loopback(port):
    import socket
    with socket.socket() as client:
        client.settimeout(2)
        try:
            client.connect(("127.0.0.1", int(port)))
        except TimeoutError:
            return "timeout"
        except (ConnectionRefusedError, PermissionError) as error:
            return str(error.winerror)
        return "connected"
"""
BLOCKED = {"timeout", "10013", "10061"}  # WSAEACCES, WSAECONNREFUSED

# The protocol peer needs no GUI imports. All observations are written under the fake Downloads.
PEER = LOOPBACK_PROBE + r"""
import json,os,sys,time
from pathlib import Path
folder = Path(sys.argv[1])
report = folder / (str(os.getpid()) + ".json")
temps = {key: os.environ[key] for key in ("TEMP", "TMP", "TMPDIR")}
for key, path in temps.items():
    (Path(path) / key).write_bytes(b"temporary")
data = dict(pid=os.getpid(), started=time.monotonic(), tmp=temps["TMPDIR"], temps=temps,
            cwd=os.getcwd(), service=os.environ["INSTANCE"],
            visible=os.getenv("UNRELATED"), checks={}, requests=[])
if "PROBE_PORT" in os.environ:
    data["loopback"] = loopback(os.environ["PROBE_PORT"])
for value in sys.argv[2:]:
    path = Path(value)
    try:
        path.read_bytes()
    except PermissionError:
        level = "none"
    else:
        try:
            path.write_bytes(b"changed")
            level = "read_write"
        except PermissionError:
            level = "read"
    data["checks"][str(path)] = level

def record():
    report.write_text(json.dumps(data), encoding="utf-8")
record()
if os.getenv("FAIL_FIRST") and not (folder / "retry").exists():
    (folder / "retry").touch()
    sys.exit(1)
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    data["requests"].append(method)
    record()
    if method == "initialize":
        result = {"protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name":"fixture", "version":"1"}}
    elif method == "tools/list":
        if os.getenv("STALL"):
            (folder / "waiting").touch()
            time.sleep(40)
        result = {"tools": [{"name":"echo.text", "description":"Echo text", "annotations":{"readOnlyHint":True},
                             "inputSchema":{"type":"object","properties":{"value":{"type":"string"}},
                                            "required":["value"]}}]}
    elif method == "tools/call":
        assert request["params"]["name"] == "echo.text"
        value = request["params"]["arguments"]["value"]
        data["value"] = value
        record()
        if value == "hang":
            time.sleep(40)
        result = {"content":[{"type":"text","text":value}], "structuredContent":{"pid":os.getpid()}}
    else:
        raise ValueError(method)
    print(json.dumps({"id":request["id"],"jsonrpc":"2.0","result":result}),flush=True)
"""


@pytest.fixture
def folders(tmp_path, monkeypatch):
    roots = [tmp_path / name for name in ("desktop", "docs", "downloads")]
    for path in roots:
        path.mkdir()
    monkeypatch.setattr(permissions, "_known_folder", dict(zip((key for key, _ in permissions._MCP_FOLDERS), roots)).get)
    monkeypatch.setenv("UNRELATED", "not allowed")
    return roots


def _server(folder, *files, env=None, timeout=10):
    return McpServerConfig(
        connection={"transport": "stdio", "command": sys.executable, "args": [
            "-I", "-S", "-u", "-c", PEER, str(folder), *map(str, files),
        ], "env": {"INSTANCE": "one", "LOCALAPPDATA": WINDOWS_LOCAL, **(env or {})}},
        default_policy={"requires_confirmation": False}, tool_timeout_seconds=timeout,
    )


def _records(folder):
    return [json.loads(path.read_text(encoding="utf-8")) for path in folder.glob("*.json")]


def _check_released(reports, count):
    assert len(reports) == count and len({r["tmp"] for r in reports}) == count
    for key in ("TEMP", "TMP", "TMPDIR"):
        paths = {Path(r["temps"][key]) for r in reports}
        assert len(paths) == count and not any(path.exists() for path in paths)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    for report in reports:
        assert not Path(report["tmp"]).parent.exists()
        process = kernel.OpenProcess(0x00100000, False, report["pid"])
        if process:
            try:
                assert kernel.WaitForSingleObject(ctypes.c_void_p(process), 0) == 0
            finally:
                kernel.CloseHandle(ctypes.c_void_p(process))
        else:
            assert ctypes.get_last_error() == 87  # No such PID.


@pytest.mark.parametrize("program", [sys.executable, str(Path(sys.base_prefix) / "python.exe")],
                         ids=["active", "base"])
def test_real_stdio_checks_access_and_starts_only_approved_calls(tmp_path, folders, program, host_port):
    desktop, docs, downloads = folders
    files = [p / "sample" for p in (*folders, tmp_path)] + [downloads / "secret.db"]
    for path in files:
        path.write_bytes(b"original")
    settings = Settings(memory_path=files[-1], mcp_config_path=tmp_path / "mcp.json")
    expected = ["read", "read", "read_write", "none", "none"]
    policy = permissions.stdio_policy(settings, Path(program).resolve(), permissions.mcp_run_root() / "test/tmp")
    assert [policy.rule_for(p).access for p in files[:-1]] == expected[:-1]
    with pytest.raises(permissions.PermissionDenied):
        policy.rule_for(files[-1])
    builtin = permissions.builtin_policy(settings, tmp_path / "sessions/one", shell=False)
    assert builtin.rule_for(files[3]).access == "read"
    server = _server(downloads, *files, env={"PROBE_PORT": str(host_port)})
    server.connection["command"] = program
    connection = resolve_mcp_connection("docs", server, tmp_path)
    with sandboxed_connection(settings, connection) as launch:
        config = json.loads(Path(launch["args"][0]).read_text(encoding="utf-8"))
        fs = config["filesystem"]
        assert str(desktop) in fs["readonlyPaths"] and str(docs) in fs["readonlyPaths"]
        assert str(downloads) in fs["readwritePaths"] and str(files[-1]) in fs["deniedPaths"]
        assert str(tmp_path) not in fs["readonlyPaths"] and tmp_path.anchor not in fs["readonlyPaths"]
        assert str(permissions.mcp_run_root()) in fs["deniedPaths"]
    bridge = McpAsyncBridge()
    try:
        registry = ToolRegistry()
        provider = McpToolProvider(settings, bridge, concurrency=1, environment={})
        bridge.run(provider.publish(registry, {"docs": server}), timeout=25, operation="publish")
        _check_released(_records(downloads), 1)
        entry, = registry.registrations()
        assert entry.original_name == "echo.text" and entry.name.startswith("docs_echo_text__")
        assert entry.policy.requires_confirmation and entry.execution_mode == "mcp_stdio"
        reviews = []

        def decide(item):
            reviews.append(item.tool_call_id)
            return "reject" if item.tool_call_id == "b" else "approve"

        replies, _ = _run(registry, tmp_path, [_call(key, entry.name, value=key) for key in "abc"], decide)
        assert sorted(reviews) == list("abc") and replies["b"].status == "error"
        for key in "ac":
            assert replies[key].status == "success" and replies[key].content[0]["text"] == key
        reports = _records(downloads)
        _check_released(reports, 3)
        assert sorted(r.get("value", "") for r in reports) == ["", "a", "c"]
        for r in reports:
            assert r["requests"].count("tools/call") == int("value" in r)
            assert r["loopback"] in BLOCKED
            assert r["checks"] == dict(zip(map(str, files), expected))
            assert r["cwd"] == str(tmp_path) and r["visible"] is None
        assert [p.read_bytes() for p in files] == [b"original", b"original", b"changed", b"original", b"original"]
    finally:
        bridge.close()


def test_real_retry_and_sibling_use_fresh_containers(tmp_path, folders, host_port):
    downloads = folders[-1]
    settings = Settings(mcp_config_path=tmp_path / "mcp.json")
    other = tmp_path / "second"
    other.mkdir()
    second = _server(downloads, env={"INSTANCE": "two", "PROBE_PORT": str(host_port)})
    second.connection["command"] = str(Path(sys.base_prefix) / "python.exe")
    second.connection["cwd"] = str(other)
    bridge = McpAsyncBridge()
    try:
        registry = ToolRegistry()
        provider = McpToolProvider(settings, bridge, concurrency=2, environment={})
        first = _server(downloads, env={"FAIL_FIRST": "1", "PROBE_PORT": str(host_port)})
        servers = {"docs": first, "retry": second}
        bridge.run(provider.publish(registry, servers), timeout=30, operation="publish")
        assert {e.source for e in registry.registrations()} == {"mcp:docs", "mcp:retry"}
        reports = _records(downloads)
        _check_released(reports, 3)
        first, retry = sorted(r["started"] for r in reports if r["service"] == "one")
        assert retry - first >= 10
        for report in reports:
            assert report["loopback"] in BLOCKED
        assert sorted((r["service"], r["cwd"], len(r["requests"])) for r in reports) == [
            ("one", str(tmp_path), 0), ("one", str(tmp_path), 2), ("two", str(other), 2),
        ]
    finally:
        bridge.close()


def test_real_timeout_and_discovery_cancel_do_not_leave_service(tmp_path, folders):
    downloads = folders[-1]
    settings = Settings(mcp_config_path=tmp_path / "mcp.json")
    bridge = McpAsyncBridge()
    try:
        registry = ToolRegistry()
        provider = McpToolProvider(settings, bridge, concurrency=1, environment={})
        bridge.run(provider.publish(registry, {"docs": _server(downloads, timeout=2)}),
                   timeout=12, operation="publish")
        entry, = registry.registrations()
        result, _ = _run(registry, tmp_path, [_call("slow", entry.name, value="hang")], lambda _: "approve")
        assert result["slow"].status == "error" and "超时" in result["slow"].content
        reports = _records(downloads)
        assert any(r.get("value") == "hang" for r in reports)
        _check_released(reports, 2)

        async def cancel():
            task = asyncio.create_task(provider.publish(registry, {"waiting": _server(downloads, env={"STALL": "1"})}))
            while not (downloads / "waiting").exists():
                await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        bridge.run(cancel(), timeout=12, operation="cancel discovery")
        assert registry.registrations() == (entry,)
        _check_released(_records(downloads), 3)
    finally:
        bridge.close()


def _run_probe(tmp_path, policy, code, *args):
    command = [sys.executable, "-I", "-S", "-c", code, *map(str, args)]
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "LOCALAPPDATA")}
    config = mxc_config(command, policy, tmp_path, env)
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    result = subprocess.run([shutil.which("wxc-exec.exe"), str(path)], timeout=15, capture_output=True,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stderr
    return result


ACCESS = """
import sys
from pathlib import Path
for value in sys.argv[1:]:
    p = Path(value)
    try:
        p.read_bytes()
    except PermissionError:
        print("none")
    else:
        try:
            p.write_bytes(b"updated")
            print("read_write")
        except PermissionError:
            print("read")
"""


def test_probe_has_no_session_and_shell_only_has_its_own(tmp_path):
    first, second = workspace_path("first"), workspace_path("second")
    probe = tmp_path / "startup/probe"
    for directory in (probe, first, second):
        directory.mkdir(parents=True)
    files = [first / "example", second / "example"]
    for file in files:
        file.write_bytes(b"original")
    for work, expected in [(probe, [b"none", b"none"]), (first, [b"read_write", b"none"])]:
        policy = permissions.builtin_policy(Settings(), work, shell=True)
        assert _run_probe(tmp_path, policy, ACCESS, *files).stdout.splitlines() == expected


def _policy(settings):
    temp = permissions.mcp_run_root() / "probe/tmp"
    temp.mkdir(parents=True, exist_ok=True)
    return permissions.stdio_policy(settings, Path(sys.executable).resolve(), temp)


def test_missing_deny_parent_cannot_silently_narrow_downloads(tmp_path, folders):
    future = folders[-1] / "future"
    settings = Settings(session_dir=future / "private")
    connection = resolve_mcp_connection("fixture", _server(folders[-1]), tmp_path)
    assert _policy(settings).rule_for(future).access == "read_write"
    with pytest.raises(SandboxError, match="无法在保留禁止路径"):
        with sandboxed_connection(settings, connection):
            pytest.fail("must stop before launch")
    assert not future.exists()


def test_real_no_exception_under_prohibited_child(tmp_path, folders):
    downloads = folders[-1]
    hidden = downloads / "private"
    hidden.mkdir()
    files = (downloads / "public", hidden / "secret", tmp_path / "other")
    for path in files:
        path.write_bytes(b"fixture")
    settings = Settings(session_dir=hidden)
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    builtin = permissions.builtin_policy(settings, work, shell=False)
    for base, expected in [(_policy(settings), b"none"), (builtin, b"read")]:
        policy = replace(base, rules=(*base.rules, permissions.PathRule(downloads, "read_write"),
                                      permissions.PathRule(files[1], "read_write")))
        with pytest.raises(permissions.PermissionDenied):
            policy.rule_for(files[1])
        fs = _filesystem(policy)
        assert str(hidden) in fs["deniedPaths"] and str(files[1]) not in fs["readwritePaths"]
        assert policy.rule_for(files[2]).access.encode() == expected
        assert _run_probe(tmp_path, policy, ACCESS, *files).stdout.splitlines() == [b"read_write", b"none", expected]
        assert files[1].read_bytes() == b"fixture"


@pytest.mark.parametrize("nested", [False, True])
def test_real_shared_folder_intersection_and_nested_downloads(tmp_path, folders, monkeypatch, nested):
    desktop, docs, old = folders
    downloads = desktop / "child" if nested else desktop
    downloads.mkdir(exist_ok=True)
    paths = (desktop, None, downloads)
    monkeypatch.setattr(permissions, "_known_folder", dict(zip((k for k, _ in permissions._MCP_FOLDERS), paths)).get)
    policy = _policy(Settings())
    files = (desktop / "one", downloads / "two", docs / "three", old / "four")
    for p in files:
        p.touch()
    expected = ["read", "read_write" if nested else "read", "none", "none"]
    assert [policy.rule_for(p).access for p in files] == expected
    assert _filesystem(replace(policy, rules=tuple(reversed(policy.rules)))) == _filesystem(policy)
    assert _run_probe(tmp_path, policy, ACCESS, *files).stdout.splitlines() == [s.encode() for s in expected]


@pytest.fixture
def host_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(2)
        address = listener.getsockname()
        with socket.create_connection(address, timeout=2) as control:
            control.sendall(b"H")
            peer, _ = listener.accept()
            with peer:
                assert peer.recv(1) == b"H"
        yield address[1]
        # An unexpected successful handshake would still be queued here.
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()


def test_network_preset_and_real_host_loopback_isolation(tmp_path, folders, host_port):
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    files = permissions.builtin_policy(Settings(), work, shell=False)
    shell = permissions.builtin_policy(Settings(), work, shell=True)
    granted = permissions.permission_delta(shell, [], "test").apply_to(shell)
    mcp = _policy(Settings())
    probe = LOOPBACK_PROBE + "import sys; print(loopback(sys.argv[1]))"
    for base, mode, disabled in [(files, "deny", True), (shell, "deny", False), (granted, "allow", False),
                                 (shell, "deny", False), (mcp, "allow", False)]:
        config = mxc_config(["example"], base, work, {})
        assert config["network"] == {"egress": {"default": mode},
                                     "ingress": {"default": "deny", "hostLoopback": "deny"}}
        assert config["ui"] == {"disable": disabled, "clipboard": "none", "injection": False}
        assert config["processContainer"]["ui"] == {"isolation": "container", "desktopSystemControl": False}
        code, = _run_probe(tmp_path, base, probe, host_port).stdout.splitlines()
        assert code.decode() in BLOCKED
        if base is granted:
            child = "import subprocess,sys;subprocess.run([sys.executable,'-I','-S','-c',*sys.argv[1:]],check=True)"
            code, = _run_probe(tmp_path, base, child, probe, host_port).stdout.splitlines()
            assert code.decode() in BLOCKED


def test_loaded_env_cannot_be_granted_even_inside_writable_folder(tmp_path, folders, caplog):
    from human_chat.config import PROJECT_ROOT
    from human_chat.settings_editor import SettingsEditor

    downloads = folders[-1]
    private = downloads / "active.env"
    other = downloads / "regular"
    key = "synthetic-probe-value"
    private.write_text(f"OPENAI_API_KEY={key}\n", encoding="utf-8")
    other.touch()
    settings, *_ = SettingsEditor(private, Settings()).prepare({})
    assert settings._dotenv_path == private and settings.openai_api_key == key
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    builtin = permissions.builtin_policy(settings, work, shell=False)
    request = [{"path": str(downloads), "access": "read_write", "reason": "fixture"}]
    builtin = permissions.permission_delta(builtin, request).apply_to(builtin)
    probe = """
import sys
for mode in ("rb", "ab"):
    try:
        with open(sys.argv[1], mode):
            print("unexpected access")
    except PermissionError:
        print("denied")
with open(sys.argv[2], "wb") as f:
    f.write(b"ok")
"""
    for policy in [builtin, _policy(settings)]:
        result = _run_probe(tmp_path, policy, probe, private, other)
        assert key.encode() not in result.stdout + result.stderr
        assert result.stdout.splitlines() == [b"denied", b"denied"] and other.read_bytes() == b"ok"
        fs = _filesystem(policy)
        assert str(downloads) in fs["readwritePaths"]
        for target in (private, PROJECT_ROOT / ".env"):
            assert str(target) in fs["deniedPaths"]
            with pytest.raises(permissions.PermissionDenied) as error:
                permissions.permission_delta(policy, [{"path": str(target), "access": "read_write", "reason": "fixture"}])
            assert key not in str(error.value)
    assert key not in caplog.text
    assert PROJECT_ROOT / ".env" in _policy(Settings()).denied
