"""Encode an effective policy for MXC and run one-shot built-in tools."""

import ctypes
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from human_chat.tool_permissions import PermissionDenied, PermissionPolicy


class SandboxError(Exception):
    """The executor failed, as distinct from a program reporting its own failure."""


def _filesystem(policy: PermissionPolicy) -> dict:
    # A denied parent with explicit child exceptions avoids scanning user or session directories.
    paths = {}
    if policy.default_access == "read":
        paths = {Path(drive): "read" for drive in os.listdrives()
                 if ctypes.windll.kernel32.GetDriveTypeW(drive) in (2, 3, 5, 6)}
    for root, allowed in policy.private_roots:
        paths[root] = "none"
        if policy.default_access == "read":
            for child in allowed:
                paths[child] = "read"
    for rule in policy.rules:
        paths[rule.path] = rule.access
    for denied in policy.denied:
        # PSEC resolves the parent, even for a nonexistent deny target. Deny the
        # first absent component instead; never omit a protected subtree.
        original = denied
        while denied != denied.parent:
            try:
                denied.parent.stat()
                break
            except FileNotFoundError:
                denied = denied.parent
        if original != denied:
            # Expanding a deny to a missing parent would also block creation
            # of that parent when the surrounding directory is writable.
            if any(p.is_relative_to(denied) and level != "none" for p, level in paths.items()) or (
                not policy.prohibited(denied) and policy.rule_for(denied).access == "read_write"
            ):
                raise SandboxError(f"无法在保留禁止路径 {original} 的同时准确授权，本次未执行。")
        paths[denied] = "none"
    return {key: [str(p) for p, level in paths.items() if level == access] for key, access in (
        ("readonlyPaths", "read"), ("readwritePaths", "read_write"), ("deniedPaths", "none"),
    )}


def mxc_config(command, policy: PermissionPolicy, cwd: Path, env: dict[str, str]):
    config = {
        "version": "1.0.0",
        "containment": "processcontainer",
        "lifecycle": {"destroyOnExit": True},
        "process": {"commandLine": subprocess.list2cmdline(command), "cwd": str(cwd),
                    "env": [f"{key}={value}" for key, value in env.items()], "inheritDefaultEnv": False},
        "filesystem": _filesystem(policy),
        "network": {"egress": {"default": "allow" if policy.public_egress else "deny"},
                    "ingress": {"default": "deny", "hostLoopback": "deny"}},
        "ui": {"disable": not policy.allow_win32k, "clipboard": "none", "injection": False},
        "processContainer": {"ui": {"isolation": "container", "desktopSystemControl": False}},
    }
    return config


def _builtin_config(command, policy, work_dir, temp, env_keys):
    env = {key: os.environ[key] for key in env_keys if key in os.environ}
    env.update(dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(temp)))
    config = mxc_config(command, policy.with_temp(temp), work_dir, env)
    config["process"]["timeout"] = 120000
    return config


def _check_executor(result):
    # wxc-exec v1.2.0 writes its diagnostic after any child stderr. An ordinary
    # non-zero child exit is not enough to identify a container failure.
    if result.returncode != 0xFFFFFFFF or not result.stderr:
        return
    lines = result.stderr.decode("utf-8", errors="replace").rstrip().rsplit("\n", 1)
    try:
        diagnostic = json.loads(lines[-1])
    except json.JSONDecodeError:
        return
    error = diagnostic.get("error") if isinstance(diagnostic, dict) else None
    if not isinstance(error, dict) or not error.get("message"):
        return
    message = str(error["message"])
    # Child stderr shares this pipe. Even a matching diagnostic cannot prove
    # that no program ran or that a partially completed write had no effect.
    if message.startswith("script timed out after 120000ms"):
        message = "工具执行超时（120 秒）"
    elif message.startswith("CreateProcessW failed"):
        message = f"程序启动失败：{message}"
    output = result.stdout.decode("utf-8", errors="replace")
    if len(lines) == 2:
        output += lines[0]
    raise SandboxError(f"错误流报告：{message}。无法确认修改及清理结果，请先检查文件内容。\n{output}".rstrip())


class SandboxExecutor:
    """Only the built-in file worker and shell use this 120-second execution path."""

    def __init__(self, executable: Path | None = None):
        self.executable = executable

    def run(self, command: list[str], policy: PermissionPolicy, work_dir: Path, *,
            stdin: bytes = b"", env_keys: tuple[str, ...]) -> subprocess.CompletedProcess:
        executable = self.executable or shutil.which("wxc-exec.exe")
        if not executable:
            raise SandboxError("无法启动沙箱，未找到 wxc-exec.exe，本次未执行。")
        started = False
        try:
            with TemporaryDirectory(dir=work_dir, prefix=".tool-") as temp:
                config = _builtin_config(command, policy, work_dir, Path(temp), env_keys)
                # The workspace parent is denied to all sessions. Only the host reads the config.
                with NamedTemporaryFile(dir=work_dir.parent, suffix=".json", mode="w",
                                        encoding="utf-8", delete_on_close=False) as file:
                    json.dump(config, file, ensure_ascii=False)
                    file.close()
                    process = subprocess.Popen([executable, file.name], stdin=subprocess.PIPE,
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                               creationflags=subprocess.CREATE_NO_WINDOW)
                    started = True
                    with process:
                        stdout, stderr = process.communicate(stdin)
                    result = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
                    _check_executor(result)
                    return result
        except PermissionDenied as exc:
            raise SandboxError(f"无法授权临时目录，本次未执行：{exc}") from exc
        except OSError as exc:
            if started:
                raise SandboxError(f"沙箱通信或清理失败，无法确认修改结果，请先检查文件内容：{exc}") from exc
            raise SandboxError(f"无法启动沙箱，本次未执行：{exc}") from exc
