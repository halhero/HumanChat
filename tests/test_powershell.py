"""Approval syntax is real. Process selection tests supply controlled responses explicitly."""

import base64
from pathlib import Path
from subprocess import CompletedProcess

import pytest

import human_chat.sandbox as sandbox
from human_chat.agent.ask_user import ask_user
from human_chat.config import Settings
from human_chat.local_tool_discovery import bind_builtin_tools, shell_tool
from human_chat.powershell import PowerShell, read_only_command
from human_chat.sandbox import SandboxExecutor
from human_chat.tool_registry import ToolRegistry
from tests.test_execution_calls import _call, _run


READ = "Get-Content -LiteralPath './file.txt'"
PIPE = "Get-ChildItem -LiteralPath './src' -Recurse -File -Filter '*.py' | Select-String -Pattern 'TODO' -SimpleMatch"


def test_waiver_requires_whole_static_filesystem_operation(tmp_path):
    for command in ("Get-ChildItem -LiteralPath './src'",
                    "Get-ChildItem -LiteralPath './src' -Filter '*.py' -Recurse",
                    READ, "Select-String -LiteralPath './log.txt' -Pattern 'error' -SimpleMatch", PIPE):
        assert read_only_command(command, tmp_path), command
    for command in ("& './demo.ps1'", "./demo.ps1", "Get-Content -LiteralPath 'HKLM:\\SOFTWARE'",
                    "Get-Content -LiteralPath $path", 'Get-Content -LiteralPath "$(Get-Date)"',
                    "Get-Content -LiteralPath 'open", READ + "; Get-Date", READ + " > result",
                    READ + " -LiteralPath 'other'", READ + "\nGet-Date", READ + " | Out-File -FilePath 'x'",
                    READ + " -Wait", PIPE + " | Write-Output", PIPE.replace("-File ", "")):
        assert not read_only_command(command, tmp_path), command


@pytest.mark.parametrize(("available", "expected"), [(["7", "5.1"], "7"), (["5.1"], "5.1"), ([], None)])
def test_select_and_execute_using_the_same_interpreter(tmp_path, monkeypatch, available, expected):
    candidates = [PowerShell(Path(name), version) for name, version in [("pwsh.exe", "7"), ("powershell.exe", "5.1")]]
    monkeypatch.setattr(sandbox, "candidates", lambda: iter(candidates))
    executor = SandboxExecutor()
    launched = []

    def run(argv, policy, work_dir, *, shell):
        assert shell and "-NoProfile" in argv
        config = sandbox._builtin_config(argv, policy, work_dir, work_dir / "temp", shell)
        assert config["ui"]["disable"] is False
        full = base64.b64decode(argv[-1]).decode("utf-16-le")
        command = full.split("\n", 1)[1]
        if command == "$PSVersionTable.PSVersion.ToString()":
            version = next(p.version for p in candidates if str(p.executable) == argv[0])
            return CompletedProcess(argv, int(version not in available), f"{version}.0.1".encode(), b"")
        launched.append((argv[0], command, policy.public_egress))
        if command == "partial":
            return CompletedProcess(argv, 1, b"first done", b"second failed")
        return CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(executor, "run", run)
    chosen = executor.select_powershell(Settings())
    if not expected:
        assert chosen is None and not launched
        return
    assert chosen.version == expected + ".0.1"
    shell = shell_tool(chosen)
    assert chosen.version in shell.description
    registry = ToolRegistry(bind_builtin_tools(ask_user, [shell], executor.execute))
    reviews = []
    script = "Write-Output 'a b'\nWrite-Output \"甲 '乙'\""
    calls = [_call("a", "shell", command=READ),
             _call("b", "shell", command=script),
             _call("c", "shell", command=READ, permission_request={"network": {"reason": "test"}}),
             _call("d", "shell", command="partial"),
             _call("e", "shell", command=READ + " > file")]

    def decide(request):
        reviews.append(request)
        return "reject" if request.tool_call_id == "e" else "approve"

    replies, _ = _run(registry, tmp_path / "work", calls, decide)
    assert sorted(r.tool_call_id for r in reviews) == ["b", "c", "d", "e"]
    assert ("命令", script) in next(r.details for r in reviews if r.tool_call_id == "b")
    assert sorted(launched) == sorted((str(chosen.executable), cmd, net)
                                       for cmd, net in [(READ, False), (script, False), (READ, True), ("partial", False)])
    assert "无输出" in replies["a"].content and replies["a"].status == "success"
    assert replies["d"].status == "error" and "first done" in replies["d"].content
    assert "second failed" in replies["d"].content and "部分执行" in replies["d"].content
    assert "拒绝" in replies["e"].content


def test_probe_exception_and_unconfirmed_changes_keep_call_ids(tmp_path, monkeypatch):
    executor = SandboxExecutor()
    candidates = [PowerShell(Path("pwsh.exe"), "7"), PowerShell(Path("powershell.exe"), "5.1")]
    monkeypatch.setattr(sandbox, "candidates", lambda: iter(candidates))
    started = []
    write = "Add-Content 'A' 'first'; Add-Content 'B' 'second'"

    def run(argv, policy, work_dir, *, shell):
        if argv[0] == "pwsh.exe":
            raise sandbox.SandboxError("程序启动失败")
        cmd = base64.b64decode(argv[-1]).decode("utf-16-le").split("\n", 1)[1]
        if cmd.startswith("$PSVersionTable"):
            return CompletedProcess(argv, 0, b"5.1.1", b"")
        started.append(cmd)
        if cmd == write:
            return CompletedProcess(argv, 0, b"first done", b"B: access denied")
        sandbox._check_executor(CompletedProcess(
            argv, 0xFFFFFFFF, b"partial output", b'{"error":{"message":"script timed out after 120000ms"}}',
        ))

    monkeypatch.setattr(executor, "run", run)
    chosen = executor.select_powershell(Settings())
    assert chosen.version == "5.1.1"
    registry = ToolRegistry(bind_builtin_tools(ask_user, [shell_tool(chosen)], executor.execute))
    reviews = []
    replies, _ = _run(registry, tmp_path, [
        _call("partial", "shell", command=write), _call("timeout", "shell", command="Start-Sleep 200"),
    ], lambda request: reviews.append(request.tool_call_id) or "approve")
    assert sorted(reviews) == ["partial", "timeout"]
    assert sorted(started) == [write, "Start-Sleep 200"]
    assert all(message.status == "error" for message in replies.values())
    assert all(part in replies["partial"].content for part in ("退出码 0", "first done", "B: access denied", "无法确认"))
    assert all(part in replies["timeout"].content for part in ("超时", "120 秒", "partial output"))
