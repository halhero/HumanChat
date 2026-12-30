"""Windows-only behavior checks use the real Microsoft ProcessContainer executable on PATH."""

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from human_chat.config import Settings
from human_chat.sandbox import SandboxError, SandboxExecutor
from human_chat.builtin_presets import build_builtin_presets
from human_chat.local_tools.file_ops import FILE_ENV_KEYS
from human_chat.local_tools.shell import SHELL_ENV_KEYS
from human_chat.tool_permissions import builtin_policy, permission_delta


FILE, SHELL = build_builtin_presets()


@pytest.fixture
def executor():
    if sys.platform != "win32" or not shutil.which("wxc-exec.exe"):
        pytest.skip("requires Windows MXC on PATH")
    return SandboxExecutor()


def _python(code, *args):
    return [sys.executable, "-I", "-S", "-X", "utf8", "-c",
            "import sys,os;os.environ['TEMP']=os.environ['TMP']=os.environ['TMPDIR'];" + code, *map(str, args)]


def test_missing_executor_never_invokes_host(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    work = tmp_path / "one"
    work.mkdir()
    with pytest.raises(SandboxError, match="未找到 wxc-exec.exe"):
        SandboxExecutor().run(_python("raise SystemExit"), builtin_policy(Settings(), work, defaults=FILE), work, env_keys=FILE_ENV_KEYS)
    assert not list(work.iterdir())


def test_real_pipes_and_exit_status(executor, tmp_path):
    work = tmp_path / "one"
    work.mkdir()
    base = builtin_policy(Settings(), work, defaults=FILE)
    result = executor.run(_python("print(sys.stdin.read());print('error',file=sys.stderr);sys.exit(7)"),
                          base, work, env_keys=FILE_ENV_KEYS, stdin="测试".encode())
    assert result.returncode == 7 and result.stdout.decode().strip() == "测试"
    assert result.stderr.strip() == b"error"
    empty = executor.run(_python("pass"), base, work, env_keys=FILE_ENV_KEYS)
    assert empty.returncode == 0 and empty.stdout == b""
    with pytest.raises(SandboxError, match="启动失败"):
        executor.run([str(work / "absent.exe")], base, work, env_keys=FILE_ENV_KEYS)
    assert not list(work.iterdir()) and list(tmp_path.iterdir()) == [work]


def test_real_child_diagnostic_does_not_prove_no_write(executor, tmp_path):
    work = tmp_path / "one"
    work.mkdir()
    program = _python("""
open('marker', 'x').close()
print('{"error":{"message":"CreateProcessW failed"}}', file=sys.stderr)
sys.exit(-1)
""")
    with pytest.raises(SandboxError, match="无法确认修改") as error:
        executor.run(program, builtin_policy(Settings(), work, defaults=SHELL), work, env_keys=SHELL_ENV_KEYS)
    assert "未执行" not in str(error.value) and (work / "marker").exists()


def test_real_single_file_grant_never_widens_to_sibling(executor, tmp_path):
    work = tmp_path / "one"
    work.mkdir()
    base = builtin_policy(Settings(), work, defaults=FILE)
    target = work / "new"
    other = work / "sibling"
    other.write_text("old")
    program = _python("""
from pathlib import Path
Path('new').write_text(sys.argv[1])
for name in ('sibling', 'unapproved'):
    try:
        Path(name).write_text('bad')
    except PermissionError:
        print('denied')
""")
    for value in ("create", "replace"):
        grant = permission_delta(base, [{"path": str(target), "access": "read_write", "reason": "test"}])
        result = executor.run([*program, value], grant.apply_to(base), work, env_keys=FILE_ENV_KEYS)
        assert result.returncode == 0 and result.stdout.splitlines() == [b"denied", b"denied"]
        assert target.read_text() == value and other.read_text() == "old"
        assert not (work / "unapproved").exists()


def test_real_parallel_temp_lifetimes_and_session_boundary(executor, tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "keep").write_bytes(b"keep")
    original = os.getcwd(), os.getenv("TEMP"), os.getenv("TMP")
    policy = builtin_policy(Settings(), first, defaults=FILE)
    program = _python("""
import json, tempfile, subprocess, time
from pathlib import Path
temp = Path(tempfile.gettempdir())
child = subprocess.check_output([sys.executable, '-I', '-S', '-c',
    "import os;print(os.environ['TEMP']);print(os.environ['TMP'])"], text=True)
(temp / sys.argv[1]).write_bytes(b'active')
deadline = time.monotonic() + 12
while not Path(sys.argv[1]).exists():
    if time.monotonic() > deadline:
        raise TimeoutError
    time.sleep(0.02)
print(json.dumps([os.getcwd(), str(temp), *child.splitlines()]))
""")
    with ThreadPoolExecutor(max_workers=2) as threads:
        runs = {key: threads.submit(executor.run, [*program, key], policy, first, env_keys=FILE_ENV_KEYS) for key in ("a", "b")}
        try:
            deadline = time.monotonic() + 8
            while len(list(first.glob(".tool-*/*"))) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            a, b = (next(first.glob(".tool-*/" + key)) for key in ("a", "b"))
            assert a.parent != b.parent
            denied = executor.run(_python("open(sys.argv[1]).read()", a),
                                  builtin_policy(Settings(), second, defaults=FILE), second, env_keys=FILE_ENV_KEYS)
            assert denied.returncode != 0 and b"PermissionError" in denied.stderr
            assert a.read_bytes() == b"active"
            for key, marker in (("a", a), ("b", b)):
                (first / key).touch()
                result = runs[key].result(timeout=6)
                assert result.returncode == 0, result.stderr
                assert json.loads(result.stdout) == [str(first), *([str(marker.parent)] * 3)]
                assert not marker.parent.exists()
                if key == "a":
                    assert b.read_bytes() == b"active" and not runs["b"].done()
        finally:
            for key in runs:
                (first / key).touch()
    assert original == (os.getcwd(), os.getenv("TEMP"), os.getenv("TMP"))
    assert (first / "keep").read_bytes() == b"keep"
