"""Real MXC file tools: only the approval/model inputs and disposable data are synthetic."""

import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event

import pytest

from human_chat.agent.ask_user import ask_user
from human_chat.config import Settings
from human_chat.local_tool_discovery import bind_builtin_tools, file_tools
from human_chat.sandbox import SandboxError, SandboxExecutor
from human_chat.tool_permissions import builtin_policy
from human_chat.tool_registry import ToolRegistry
from tests.test_execution_calls import _call, _run


@pytest.fixture
def executor():
    if sys.platform != "win32" or not shutil.which("wxc-exec.exe"):
        pytest.skip("requires Windows MXC on PATH")
    return SandboxExecutor()


def _files(executor):
    return ToolRegistry(bind_builtin_tools(ask_user, file_tools(), executor.execute))


def test_read_through_agent_preserves_id_path_and_empty_success(executor, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "空").touch()
    (work / "mixed").write_bytes("甲\r\n乙\n末行".encode("utf-8-sig"))
    (work / "broken").write_bytes(b"\xff\xfe")
    sent = []
    run = executor.run

    def inspect(command, policy, directory, *, stdin):
        sent.append(json.loads(stdin))
        return run(command, policy, directory, stdin=stdin)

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
    base = builtin_policy(Settings(), work, shell=False)
    for path, expected in [(text, names), (folder, ["src-a/", "src-b/", *names])]:
        rows = []
        while len(rows) < len(expected):
            args = {"path": str(path)}
            if rows:
                args["offset"] = len(rows) + 1
            page = executor.execute("read", args, base, work)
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
    assert executor.execute("read", {"path": str(work), "limit": 1}, base, work).startswith("1: 目录/\n")


def test_missing_result_is_not_an_empty_read(monkeypatch):
    executor = SandboxExecutor()
    monkeypatch.setattr(executor, "run", lambda *a, **kw: CompletedProcess([], 1, b"", b""))
    with pytest.raises(SandboxError, match="无法确认读取"):
        executor.execute("read", {"path": "file"}, None, None)


def test_write_uses_only_approved_operation_and_body(executor, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    target = work / "报告.md"
    registry = _files(executor)
    properties = registry.get_registration("write").model_schema["function"]["parameters"]["properties"]
    assert set(properties) == {"path", "content", "purpose"}
    payloads = []
    run = executor.run

    def record(*args, stdin):
        payloads.append(json.loads(stdin)["arguments"])
        return run(*args, stdin=stdin)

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
    target.rename(work / "saved")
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
        active = pool.submit(first.execute, "write", args, None, one)
        try:
            assert entered.wait(3)
            for _ in range(2):
                with pytest.raises(SandboxError, match="正在被其他工具修改"):
                    other.execute("write", args, None, two)
            assert not launches
            with pytest.raises(SandboxError, match="启动失败"):
                other.execute("write", {**args, "path": str(two / "different")}, None, two)
        finally:
            release.set()
        with pytest.raises(SandboxError, match="超时"):
            active.result()
    for _ in range(2):
        with pytest.raises(SandboxError, match="启动失败"):
            other.execute("write", args, None, two)
    assert launches == [str(two / "different"), str(target), str(target)]


def test_missing_write_reply_warns_about_possible_changes(monkeypatch):
    executor = SandboxExecutor()
    monkeypatch.setattr(executor, "run", lambda *a, **kw: CompletedProcess([], 1, b"", b""))
    with pytest.raises(SandboxError, match="无法确认文件是否已修改"):
        executor.execute("write", {"path": "file", "content": "hello", "write_operation": "create"}, None, None)
