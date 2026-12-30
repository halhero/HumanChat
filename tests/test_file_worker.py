"""Real MXC file tools and controlled transport failures with disposable data."""

import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event
from unittest.mock import MagicMock

import pytest
from langchain_core.tools import tool

import human_chat.sandbox as sandbox
from human_chat.config import Settings
from human_chat.builtin_presets import build_builtin_presets
from human_chat.local_tool_discovery import _bind_sandbox_entry
from human_chat.local_tools.file_ops import FILE_ENV_KEYS, file_specs
from human_chat.local_tools import file_worker
from human_chat.local_tools.shell import SHELL_ENV_KEYS
from human_chat.sandbox import SandboxError, SandboxExecutor
from human_chat.tool_permissions import builtin_policy
from human_chat.tool_registry import ToolRegistry
from tests.test_execution_calls import _call, _run


FILE, _ = build_builtin_presets()
SPECS = {spec.worker: spec for spec in file_specs(FILE)}


@pytest.fixture
def executor(monkeypatch):
    if sys.platform != "win32" or not shutil.which("wxc-exec.exe"):
        pytest.skip("requires Windows MXC on PATH")
    encode = sandbox._builtin_config

    def check_config(command, policy, work_dir, temp, env_keys):
        config = encode(command, policy, work_dir, temp, env_keys)
        assert env_keys in (FILE_ENV_KEYS, SHELL_ENV_KEYS)
        assert config["ui"]["disable"] is (env_keys == FILE_ENV_KEYS)
        assert config["process"]["timeout"] == 120000
        return config

    monkeypatch.setattr(sandbox, "_builtin_config", check_config)
    return SandboxExecutor()


def _files(executor):
    return ToolRegistry(_bind_sandbox_entry(tool(file_worker.OPERATIONS[name]), spec, executor)
                        for name, spec in SPECS.items())


@pytest.mark.parametrize("exists", [False, True])
def test_directory_during_operation_only_review_is_never_overwritten(executor, tmp_path, exists):
    writer = replace(SPECS["write"], defaults=replace(FILE, workspace=FILE.temporary))
    registry = ToolRegistry([_bind_sandbox_entry(tool(file_worker.write), writer, executor)])
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    target = work / "test"
    if exists:
        target.write_text("keep")

    def change(review):
        assert "本次文件授权" not in repr(review)
        assert ("覆盖已有文件" if exists else "新建文件") in repr(review)
        if exists:
            target.rename(work / "saved")
        target.mkdir()
        return "approve"

    call = _call("x", "write", path="test", content="new", purpose="save")
    replies, _ = _run(registry, work, [call], change)
    assert replies["x"].status == "error" and target.is_dir()
    if exists:
        assert (work / "saved").read_text() == "keep"


def test_read_through_agent_preserves_id_path_and_empty_success(executor, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "空").touch()
    (work / "mixed").write_bytes("甲\r\n乙\n末行".encode("utf-8-sig"))
    (work / "broken").write_bytes(b"\xff\xfe")
    sent = []
    run = executor.run

    def inspect(command, policy, directory, *, stdin, env_keys):
        sent.append(json.loads(stdin))
        return run(command, policy, directory, stdin=stdin, env_keys=env_keys)

    monkeypatch.setattr(executor, "run", inspect)
    calls = [_call(name, "read", path=name, purpose="not sent")
             for name in ("空", "mixed", "broken", "absent", "../other/blocked")]
    replies, _ = _run(_files(executor), work, calls, pytest.fail)
    assert len(sent) == 4
    for request in sent:
        assert request == {"tool_name": "read", "arguments": {
            "path": request["arguments"]["path"], "offset": 1, "limit": 2000,
        }}
    assert {Path(r["arguments"]["path"]) for r in sent} == {work / c["id"] for c in calls[:-1]}
    assert replies["空"].status == "success" and replies["空"].content == ""
    assert replies["mixed"].content == "1: 甲\n2: 乙\n3: 末行"
    assert "INVALID_UTF8" in replies["broken"].content
    assert "absent" in replies["absent"].content
    assert all(replies[c["id"]].status == "error" for c in calls[2:])


@pytest.mark.parametrize("wide", [False, True])
def test_directory_and_text_pages_use_actual_offset(executor, tmp_path, wide):
    work = tmp_path / "work"
    work.mkdir()
    folder = work / "目录"
    folder.mkdir()
    names = [("测试" * 18 if wide else "") + f"{i:04}" for i in range(1200 if wide else 2001)]
    for name in names:
        (folder / name).touch()
    text = work / "正文"
    text.write_text("\n".join(names), encoding="utf-8")
    for name in ("src-b", "src-a"):
        (folder / name).mkdir()
        (folder / name / "ignored").touch()
    base = builtin_policy(Settings(), work, defaults=FILE)
    for path, expected in [(text, names), (folder, ["src-a/", "src-b/", *names])]:
        rows = []
        while len(rows) < len(expected):
            args = {"path": str(path)}
            if rows:
                args["offset"] = len(rows) + 1
            page = SPECS["read"].execute(executor, args, base, work)
            assert len(page.encode()) <= 51200
            assert not list(work.glob(".tool-*"))
            lines = page.splitlines()
            next_page = re.search(r"offset=(\d+)$", lines[-1])
            if next_page:
                lines.pop()
            if not rows:
                assert 0 < len(lines) < 2000 if wide else len(lines) == 2000
            assert lines
            rows.extend(lines)
            if len(rows) < len(expected):
                assert int(next_page[1]) == len(rows) + 1
            else:
                assert not next_page
        assert rows == [f"{n}: {value}" for n, value in enumerate(expected, 1)]
    assert SPECS["read"].execute(executor, {"path": str(work), "limit": 1}, base, work).startswith("1: 目录/\n")


def test_missing_result_is_not_an_empty_read(monkeypatch):
    executor = SandboxExecutor()
    monkeypatch.setattr(executor, "run", lambda *a, **kw: CompletedProcess([], 1, b"", b""))
    with pytest.raises(SandboxError, match="无法确认读取"):
        SPECS["read"].execute(executor, {"path": "file"}, None, None)


@pytest.mark.parametrize(("name", "args"), [
    ("read", {}), ("write", {"content": "replacement"}), ("edit", {"old_text": "old", "new_text": "new"}),
])
def test_timeout_after_launch_is_one_error_without_replay(executor, tmp_path, monkeypatch, name, args):
    work = tmp_path / "work"
    work.mkdir()
    target = work / "target"
    target.write_bytes(b"old")
    process = MagicMock(returncode=0xFFFFFFFF, args=["wxc-exec.exe"])

    def interrupt(payload):
        request = json.loads(payload)
        assert request["tool_name"] == name and "timeout" not in request["arguments"]
        if name == "write":
            target.write_bytes(b"partial")
        return b"", b'{"error":{"message":"script timed out after 120000ms"}}'

    process.communicate.side_effect = interrupt
    launch = MagicMock(return_value=process)
    monkeypatch.setattr(sandbox.subprocess, "Popen", launch)

    def approve(request):
        launch.assert_not_called()
        return "approve"

    call = _call("original", name, path="target", purpose="check", **args)
    replies, _ = _run(_files(executor), work, [call], approve)
    launch.assert_called_once()
    process.communicate.assert_called_once()
    result = replies["original"]
    assert result.status == "error" and "超时（120 秒）" in result.content
    if name != "read":
        assert "无法确认" in result.content and "检查文件内容" in result.content
    assert target.read_bytes() == (b"partial" if name == "write" else b"old")
    assert not list(work.glob(".tool-*"))


def test_write_uses_only_approved_operation_and_body(executor, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    target = work / "报告.md"
    registry = _files(executor)
    properties = registry.get_registration("write").model_schema["function"]["parameters"]["properties"]
    assert set(properties) == {"path", "content", "purpose"}
    payloads = []
    run = executor.run

    def record(*args, stdin, env_keys):
        payloads.append(json.loads(stdin)["arguments"])
        return run(*args, stdin=stdin, env_keys=env_keys)

    monkeypatch.setattr(executor, "run", record)
    body = '甲\n"乙"\r\n末行'
    call = _call("id", "write", path=target.name, content=body, purpose="private")

    def send(decide):
        return _run(registry, work, [call], decide)[0]["id"]

    assert "拒绝" in send(lambda _: "reject").content and not payloads

    def raced(review):
        assert "新建" in repr(review) and "甲" not in repr(review) and "private" not in repr(review)
        target.write_bytes(b"created by another process")
        return "approve"

    conflict = send(raced)
    assert conflict.status == "error" and "未覆盖" in conflict.content
    assert target.read_bytes() == b"created by another process"

    def overwrite(review):
        assert "覆盖" in repr(review) and "甲" not in repr(review)
        target.write_bytes(b"changed during review")
        return "approve"

    assert send(overwrite).status == "success" and target.read_bytes() == body.encode()
    def removed(review):
        target.rename(work / "saved")
        return "approve"

    stale = send(removed)
    assert stale.status == "error" and not target.exists()
    assert send(lambda _: "approve").status == "success" and target.read_bytes() == body.encode()
    assert payloads == [{"path": str(target), "content": body, "write_operation": op}
                        for op in ("create", "overwrite", "create")]


def test_same_target_reserved_until_final_exit_across_executors(tmp_path, monkeypatch):
    one, two = tmp_path / "sessions/one", tmp_path / "sessions/two"
    one.mkdir(parents=True)
    two.mkdir()
    target = tmp_path / "shared"
    target.write_bytes(b"old")
    args = {"path": str(target), "content": "test", "write_operation": "overwrite"}
    first, other = SandboxExecutor(), SandboxExecutor()
    entered, release = Event(), Event()
    launches = []

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        raise SandboxError("超时")

    def fast(*args, **kwargs):
        launches.append(json.loads(kwargs["stdin"])["arguments"]["path"])
        raise SandboxError("启动失败")

    monkeypatch.setattr(first, "run", slow)
    monkeypatch.setattr(other, "run", fast)
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(SPECS["write"].execute, first, args, None, one)
        try:
            assert entered.wait(3)
            for name in ("write", "edit", "write"):
                with pytest.raises(SandboxError, match="正在被其他工具修改"):
                    SPECS[name].execute(other, args, None, two)
            assert not launches
            with pytest.raises(SandboxError, match="启动失败"):
                SPECS["write"].execute(other, {**args, "path": str(two / "different")}, None, two)
        finally:
            release.set()
        with pytest.raises(SandboxError, match="超时"):
            active.result()
    for _ in range(2):
        with pytest.raises(SandboxError, match="启动失败"):
            SPECS["write"].execute(other, args, None, two)
    assert launches == [str(two / "different"), str(target), str(target)]


def test_missing_write_reply_warns_about_possible_changes(monkeypatch):
    executor = SandboxExecutor()
    monkeypatch.setattr(executor, "run", lambda *a, **kw: CompletedProcess([], 1, b"", b""))
    with pytest.raises(SandboxError, match="无法确认文件是否已修改"):
        SPECS["write"].execute(executor, {"path": "file", "content": "hello", "write_operation": "create"}, None, None)


@pytest.mark.parametrize(("before", "old", "new", "after"), [
    ("\ufeff甲\r\n金额=1\n末行", "金额=1", "金额=2\n单价=2", "\ufeff甲\r\n金额=2\r\n单价=2\n末行"),
    ("行\n正文\r\n末行\n", "正文", "新\r\n内容", "行\n新\n内容\r\n末行\n"),
    ("一行", "一行", "分\r\n行", "分\n行"),
    ("head\r\n  甲  \r\n    乙\t\r\ntail\r\n", "  甲\n    乙", "  新\n    文", "head\r\n  新\r\n    文\r\ntail\r\n"),
])
def test_edit_external_original_preserves_bytes(executor, tmp_path, before, old, new, after):
    work = tmp_path / "sessions/one"
    work.mkdir(parents=True)
    target = tmp_path / "外部原件"
    target.write_bytes(before.encode())
    reviews = []
    calls = [_call("edit1", "edit", path=str(target), old_text=old, new_text=new, purpose="fix")]
    results, _ = _run(_files(executor), work, calls, lambda r: reviews.append(r) or "approve")
    assert len(reviews) == 1 and ("目标路径", str(target)) in reviews[0].details
    assert results["edit1"].status == "success", results["edit1"].content
    assert target.read_bytes() == after.encode() and not list(work.iterdir())


def test_edit_indent_mismatch_requires_separate_exact_call(executor, tmp_path):
    target = tmp_path / "source.py"
    original = b"if ready:\n    prepare()\n    log()\n    save()\n"
    target.write_bytes(original)
    registry = _files(executor)
    approvals = []

    def edit(key, old, new):
        call = _call(key, "edit", path=target.name, old_text=old, new_text=new, purpose="update")
        results, _ = _run(registry, tmp_path, [call], lambda req: approvals.append(req.tool_call_id) or "approve")
        return results[key]

    refused = edit("unindented", "log()\nsave()", "log()\nsend()")
    assert refused.status == "error"
    assert all(part in refused.content for part in ("INDENT_UNRESOLVED", "第 3 行", "整段缩进不同", "未写入"))
    assert target.read_bytes() == original
    exact = edit("exact", "    log()\n    save()", "    log()\n    send()")
    assert approvals == ["unindented", "exact"] and exact.status == "success"
    assert target.read_bytes() == original.replace(b"save()", b"send()")


@pytest.mark.parametrize(("body", "old", "new", "reason"), [
    ("abc\nabc", "abc", "line", "多处精确"),
    ("a   \r\nb\na\t\nb", "a\nb", "change", "多处格式"),
    ("abc", "missing", "line", "未找到原文"),
    ("", " ", "abc", "未找到原文"),
    ("top\n1234567890\nend", "1234567899", "correct", "第 2 行起：1234567890"),
    ("abc\n", "abc\n", "abc", "末尾换行"),
    ("abc", "bc", "x\n", "末尾换行"),
    ("abc\r\ndef", "\n", "", "截断了 CRLF"),
    (b"\xff\xfe", "bad", "fixed", "INVALID_UTF8"),
])
def test_edit_without_safe_unique_match_never_writes(executor, tmp_path, body, old, new, reason):
    target = tmp_path / "old"
    original = body if isinstance(body, bytes) else body.encode()
    target.write_bytes(original)
    result, _ = _run(_files(executor), tmp_path, [
        _call("edit", "edit", path="old", old_text=old, new_text=new, purpose="update"),
    ], lambda _: "approve")
    assert result["edit"].status == "error" and reason in result["edit"].content
    assert target.read_bytes() == original


def test_application_file_calls_block_active_and_default_env(executor, tmp_path, monkeypatch):
    import asyncio

    from langchain_core.messages import AIMessage, ToolMessage

    from human_chat.application import open_human_chat_application
    from human_chat.config import PROJECT_ROOT
    from human_chat.conversation import ConversationService
    from human_chat.session_workspace import workspace_path
    from tests.application_settings import isolated_settings
    from tests.model_fakes import FakeChatModel

    settings = isolated_settings(tmp_path)
    settings.react_tool_call_limit = 5
    settings._dotenv_path = tmp_path / "active.env"
    settings._dotenv_path.write_text("probe=private-sentinel", encoding="utf-8")
    calls = [
        _call("default", "read", path=str(PROJECT_ROOT / ".env"), purpose="test"),
        _call("active", "read", path=str(settings._dotenv_path), purpose="test"),
        _call("public", "read", path="notes.txt", purpose="test"),
        _call("update", "write", path="out.txt", content="ok", purpose="test"),
        _call("missing", "write", path="invalid", purpose="test"),
    ]
    model = FakeChatModel([AIMessage(content="", tool_calls=calls), AIMessage(content="done")])
    monkeypatch.setattr("human_chat.agent.graph.create_chat_model", lambda _: model)

    async def run():
        with open_human_chat_application(settings) as app:
            session = app.create_session()
            work = workspace_path(session.id)
            (work / "notes.txt").write_text("needle=public", encoding="utf-8")
            service = ConversationService(app)
            stream = await service.start_turn(session.id, "files")
            decisions = []
            async with asyncio.timeout(20):
                async for event in service.iter_events(stream):
                    if event.type == "review.updated" and event.data["items"]:
                        item, = event.data["items"]
                        assert not (work / "out.txt").exists()
                        decisions.append(item["title"])
                        service.submit_review(stream.turn_id, item["item_id"], {"decision": "approve"})
            assert event.type == "turn.completed" and decisions == ["确认执行 write"]
            assert (work / "out.txt").read_text() == "ok" and not (work / "invalid").exists()
            assert settings._dotenv_path.read_text() == "probe=private-sentinel"
            feedback = [m for m in model.calls[1] if isinstance(m, ToolMessage)]
            assert len(feedback) == 5 and "private-sentinel" not in repr(feedback)
            replies = {m.tool_call_id: m for m in feedback}
            for key in ("default", "active"):
                assert replies[key].status == "error" and "禁止访问" in replies[key].content
            assert replies["public"].content == "1: needle=public"
            assert replies["update"].status == "success" and replies["missing"].status == "error"

    asyncio.run(run())
