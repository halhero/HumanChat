"""Real Windows MXC probes for built-in tools only, using synthetic directories."""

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
from human_chat.builtin_presets import AccessBand, build_builtin_presets
from human_chat.config import Settings
from human_chat.sandbox import SandboxError, _filesystem, mxc_config
from human_chat.session_workspace import workspace_path


FILE, SHELL = build_builtin_presets()
pytestmark = pytest.mark.skipif(sys.platform != "win32" or not shutil.which("wxc-exec.exe"),
                                 reason="requires Windows and signed MXC on PATH")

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


@pytest.fixture
def folders(tmp_path):
    roots = [tmp_path / name for name in ("desktop", "docs", "downloads")]
    for path in roots:
        path.mkdir()
    return roots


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
        policy = permissions.builtin_policy(Settings(), work, defaults=SHELL)
        assert _run_probe(tmp_path, policy, ACCESS, *files).stdout.splitlines() == expected


def _policy(settings, tmp_path, *rules):
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True, exist_ok=True)
    base = permissions.builtin_policy(settings, work, defaults=FILE)
    return replace(base, rules=(*base.rules, *rules))


def test_missing_deny_parent_cannot_silently_narrow_downloads(tmp_path, folders):
    future = folders[-1] / "future"
    settings = Settings(session_dir=future / "private")
    policy = _policy(settings, tmp_path, permissions.PathRule(folders[-1], "read_write"))
    assert policy.rule_for(future).access == "read_write"
    with pytest.raises(SandboxError, match="无法在保留禁止路径"):
        _filesystem(policy)
    assert not future.exists()


def test_real_no_exception_under_prohibited_child(tmp_path, folders):
    downloads = folders[-1]
    hidden = downloads / "private"
    hidden.mkdir()
    files = (downloads / "public", hidden / "secret", tmp_path / "other")
    for path in files:
        path.write_bytes(b"fixture")
    settings = Settings(session_dir=hidden)
    policy = _policy(settings, tmp_path, permissions.PathRule(downloads, "read_write"),
                     permissions.PathRule(files[1], "read_write"))
    with pytest.raises(permissions.PermissionDenied):
        policy.rule_for(files[1])
    fs = _filesystem(policy)
    assert str(hidden) in fs["deniedPaths"] and str(files[1]) not in fs["readwritePaths"]
    assert policy.rule_for(files[2]).access.encode() == b"read"
    assert _run_probe(tmp_path, policy, ACCESS, *files).stdout.splitlines() == [b"read_write", b"none", b"read"]
    assert files[1].read_bytes() == b"fixture"


@pytest.mark.parametrize("nested", [False, True])
def test_real_shared_folder_intersection_and_nested_downloads(tmp_path, folders, nested, monkeypatch):
    desktop, docs, old = folders
    downloads = desktop / "child" if nested else desktop
    downloads.mkdir(exist_ok=True)
    locations = {permissions._FOLDER_IDS["desktop"]: desktop, permissions._FOLDER_IDS["downloads"]: downloads}
    monkeypatch.setattr(permissions, "_known_folder", locations.get)
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    policy = permissions.builtin_policy(Settings(), work, defaults=replace(
        FILE, desktop=AccessBand("read", "read"), downloads=SHELL.workspace,
    ))
    files = (desktop / "one", downloads / "two", docs / "three", old / "four")
    for p in files:
        p.touch()
    expected = ["read", "read_write" if nested else "read", "read", "read"]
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


def test_network_preset_and_real_host_loopback_isolation(tmp_path, host_port):
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    files = permissions.builtin_policy(Settings(), work, defaults=FILE)
    shell = permissions.builtin_policy(Settings(), work, defaults=SHELL)
    granted = permissions.permission_delta(shell, [], "test").apply_to(shell)
    probe = LOOPBACK_PROBE + "import sys; print(loopback(sys.argv[1]))"
    for base, mode, disabled in [(files, "deny", True), (shell, "deny", False), (granted, "allow", False),
                                 (shell, "deny", False)]:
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


def test_real_inheritance_and_single_file_grant(tmp_path, monkeypatch):
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    paths = [work / "one", work / "two"]
    for path in paths:
        path.touch()
    monkeypatch.setattr(permissions, "_known_folder", lambda _: work)
    base = permissions.builtin_policy(Settings(), work, defaults=SHELL)
    assert _run_probe(tmp_path, base, ACCESS, *paths).stdout.splitlines() == [b"read_write"] * 2
    explicit = permissions.builtin_policy(Settings(), work, defaults=replace(SHELL, documents=SHELL.ordinary))
    request = [{"path": str(paths[0]), "access": "read_write", "reason": "one"}]
    effective = permissions.permission_delta(explicit, request).apply_to(explicit)
    assert effective.rule_for(work).access == "read"
    assert _run_probe(tmp_path, effective, ACCESS, *paths).stdout.splitlines() == [b"read_write", b"read"]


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
    request = [{"path": str(downloads), "access": "read_write", "reason": "fixture"}]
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
    database = downloads / "private.sqlite"
    database.write_bytes(b"fixture")
    settings = settings.model_copy(update={"memory_path": database})
    base = permissions.builtin_policy(settings, work, defaults=FILE)
    policy = permissions.permission_delta(base, request).apply_to(base)
    assert _run_probe(tmp_path, policy, ACCESS, database, other).stdout.splitlines() == [b"none", b"read_write"]
    assert database.read_bytes() == b"fixture"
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
    assert PROJECT_ROOT / ".env" in policy.denied
