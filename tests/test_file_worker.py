"""Real MXC file tools: only the approval/model inputs and disposable data are synthetic."""

import json
import re
import shutil
import sys
from pathlib import Path
from subprocess import CompletedProcess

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
