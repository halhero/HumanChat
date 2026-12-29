"""Windows directories for user files, separate from session metadata."""

import os
from pathlib import Path

from human_chat.logging_config import get_logger

logger = get_logger(__name__)


class WorkspaceError(Exception):
    """The session's working directory cannot be used."""


def workspace_root() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if not local or not Path(local).is_absolute():
        raise WorkspaceError("无法定位工作目录。请检查 Windows 本地应用数据目录 LOCALAPPDATA。")
    return Path(local) / "HumanChat" / "workspaces"


def workspace_path(session_id: str) -> Path:
    return workspace_root() / session_id


def require_workspace(session_id: str) -> Path:
    """Open the directory without enumerating its files or creating a replacement."""
    path = workspace_path(session_id)
    try:
        with os.scandir(path):
            return path
    except OSError as exc:
        raise WorkspaceError(
            "当前会话的工作目录不存在或无法访问，暂时无法发送消息。\n"
            f"本会话的预设工作目录：{path}\n"
            "请将原文件夹放回以上位置，或恢复访问权限，再重新进入本会话。"
            "也可以切换或新建会话。"
        ) from exc


def create_workspace(session_id: str) -> Path:
    path = workspace_path(session_id)
    try:
        path.mkdir(parents=True)
    except OSError as exc:
        logger.exception("Cannot create session workspace %s", path)
        raise WorkspaceError(
            f"无法创建工作目录 {path}：{exc.strerror}。请检查路径和写入权限后再次点击“新建对话”。"
        ) from exc
    return path


def discard_empty_workspace(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        logger.exception("Could not remove newly created session workspace %s", path)
