"""Approval syntax, controlled selection and real MXC execution through both agents."""

import asyncio
import base64
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess

import pytest

import human_chat.sandbox as sandbox
from human_chat.local_tools import shell as shell_module
import human_chat.tool_permissions as permissions
from human_chat.agent.ask_user import ask_user
from human_chat.config import Settings
from human_chat.builtin_presets import build_builtin_presets
from human_chat.local_tool_discovery import bind_builtin_tools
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


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("wxc-exec.exe"), reason="requires Windows MXC")
@pytest.mark.parametrize(("mode", "fallback"), [("react", False), ("plan_execute", False), ("react", True)])
def test_shell_through_application_keeps_review_and_run_identical(
    tmp_path, monkeypatch, mode, fallback, isolate_session_workspaces,
):
    from langchain_core.messages import AIMessage, ToolMessage

    import human_chat.session_workspace as workspace
    from human_chat.application import open_human_chat_application
    from human_chat.character import Character
    from human_chat.conversation import ConversationService
    from tests.application_settings import isolated_settings
    from tests.model_fakes import FakeChatModel

    if fallback:
        windows_ps = next((p for p in shell_module.candidates() if p.version == "5.1"), None)
        if windows_ps is None:
            pytest.skip("requires Windows PowerShell 5.1")
        missing = PowerShell(tmp_path / "missing.exe", "7")
        monkeypatch.setattr(shell_module, "candidates", lambda: iter([missing, windows_ps]))

    # MXC puts the Temp PSDrive under the real Windows profile. Isolate the
    # session directory itself instead of moving the OS profile for this test.
    monkeypatch.setattr(workspace, "workspace_path", lambda key: tmp_path / "sessions-work" / key)
    monkeypatch.setenv("LOCALAPPDATA", isolate_session_workspaces)
    plan = mode == "plan_execute"
    command = ("$PSVersionTable.PSVersion.ToString()\n(Get-Location).ProviderPath\n"
               "Add-Content -LiteralPath './中文 文件.txt' -Value \"甲 '乙'\" -Encoding UTF8\n"
               "Get-Content -LiteralPath './中文 文件.txt' -Encoding UTF8")
    call = AIMessage(content="", tool_calls=[_call("cmd", "shell", command=command)])
    done = AIMessage(content="", tool_calls=[_call("done", "StepResultSubmission", status="completed", result="ok")])
    model = FakeChatModel(
        [call, *([done] if plan else []), AIMessage(content="done")],
        [{"outcome": "resolved", "resolved_request": "check", "execution_mode": mode},
         *([{"steps": [{"instruction": "check", "success_criteria": "done", "review_after": False}]}]
           if plan else [])],
    )
    monkeypatch.setattr("human_chat.agent.graph.create_chat_model", lambda _: model)

    async def run():
        character = Character(id="fixture", name="fixture", system_prompt="test", reply_language="zh")
        with open_human_chat_application(isolated_settings(tmp_path), character=character) as app:
            service = ConversationService(app)
            session = app.create_session()
            work = workspace.workspace_path(session.id)
            target = work / "中文 文件.txt"
            try:
                stream = await service.start_turn(session.id, "check")
                async with asyncio.timeout(30):
                    async for event in service.iter_events(stream):
                        if event.type == "review.updated" and event.data["items"]:
                            item, = event.data["items"]
                            details = {row["label"]: row["value"] for row in item["details"]}
                            assert details["命令"] == command and details["工作目录"] == str(work)
                            assert not target.exists()
                            service.submit_review(stream.turn_id, item["item_id"], {"decision": "approve"})
            finally:
                await service.shutdown()
            assert event.type == "turn.completed" and "shell" in model.visible_tools[0]
            result, = [m for m in model.calls[1] if isinstance(m, ToolMessage)]
            assert result.tool_call_id == "cmd" and result.status == "success", result.content
            version, cwd, text = result.content.splitlines()
            assert version.startswith(("7.", "5.1.")) and Path(cwd) == work
            if fallback:
                assert version.startswith("5.1.")
            assert text == "甲 '乙'" and target.read_text(encoding="utf-8-sig").splitlines() == [text]

    asyncio.run(run())


@pytest.mark.parametrize(("available", "expected"), [(["7", "5.1"], "7"), (["5.1"], "5.1"), ([], None)])
def test_select_and_execute_using_the_same_interpreter(tmp_path, monkeypatch, available, expected):
    candidates = [PowerShell(Path(name), version) for name, version in [("pwsh.exe", "7"), ("powershell.exe", "5.1")]]
    monkeypatch.setattr(shell_module, "candidates", lambda: iter(candidates))
    executor = SandboxExecutor()
    launched = []

    def run(argv, policy, work_dir, *, env_keys):
        assert env_keys == shell_module.SHELL_ENV_KEYS and "-NoProfile" in argv
        config = sandbox._builtin_config(argv, policy, work_dir, work_dir / "temp", env_keys)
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
    files, shell = build_builtin_presets()
    registry = ToolRegistry(bind_builtin_tools(ask_user, Settings(), executor, file_defaults=files, shell_defaults=shell))
    chosen = registry.get_registration("shell").builtin.interpreter if "shell" in registry else None
    if not expected:
        assert chosen is None and not launched
        return
    assert chosen.version == expected + ".0.1"
    assert chosen.version in registry.get_registration("shell").description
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
    monkeypatch.setattr(shell_module, "candidates", lambda: iter(candidates))
    started = []
    write = "Add-Content 'A' 'first'; Add-Content 'B' 'second'"

    def run(argv, policy, work_dir, *, env_keys):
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
    files, shell = build_builtin_presets()
    registry = ToolRegistry(bind_builtin_tools(ask_user, Settings(), executor, file_defaults=files, shell_defaults=shell))
    chosen = registry.get_registration("shell").builtin.interpreter if "shell" in registry else None
    assert chosen.version == "5.1.1"
    reviews = []
    replies, _ = _run(registry, tmp_path, [
        _call("partial", "shell", command=write), _call("timeout", "shell", command="Start-Sleep 200"),
    ], lambda request: reviews.append(request.tool_call_id) or "approve")
    assert sorted(reviews) == ["partial", "timeout"]
    assert sorted(started) == [write, "Start-Sleep 200"]
    assert all(message.status == "error" for message in replies.values())
    assert all(part in replies["partial"].content for part in ("退出码 0", "first done", "B: access denied", "无法确认"))
    assert all(part in replies["timeout"].content for part in ("超时", "120 秒", "partial output"))


@pytest.mark.parametrize("binding_lost", [False, True])
def test_probe_rebinds_before_each_candidate(tmp_path, monkeypatch, binding_lost):
    files, shell = build_builtin_presets()
    shell = replace(shell, documents=shell.ordinary)
    candidates = [PowerShell(Path("pwsh.exe"), "7"), PowerShell(Path("powershell.exe"), "5.1")]
    monkeypatch.setattr(shell_module, "candidates", lambda: iter(candidates))
    first, second = tmp_path / "before", tmp_path / "after"
    first.mkdir()
    second.mkdir()
    launched = []

    def lookup(_):
        return first if not launched else (None if binding_lost else second)

    def run(argv, policy, work_dir, *, env_keys):
        launched.append(argv[0])
        current = first if len(launched) == 1 else second
        assert policy.rule_for(current).path == current
        if current == first:
            raise sandbox.SandboxError("first unavailable")
        assert policy.rule_for(first).path != first
        return CompletedProcess(argv, 0, b"5.1.2", b"")

    monkeypatch.setattr(permissions, "_known_folder", lookup)
    executor = SandboxExecutor()
    monkeypatch.setattr(executor, "run", run)
    entries = bind_builtin_tools(ask_user, Settings(), executor, file_defaults=files, shell_defaults=shell)
    assert [e.name for e in entries] == ["ask_user", "read", "write", "edit"] + ([] if binding_lost else ["shell"])
    assert launched == (["pwsh.exe"] if binding_lost else ["pwsh.exe", "powershell.exe"])
