from langchain_core.tools import tool

from human_chat.config import PROJECT_ROOT
from human_chat.logging_config import get_logger
from human_chat.tools import list_project_files, read_project_file, search_project_text


logger = get_logger(__name__)
_PROJECT_READ_POLICY = {"read_only": True, "requires_confirmation": False}


@tool("list_project_files")
def list_project_files_tool() -> str:
    """List readable files inside the HumanChat project."""
    return _run_project_tool("list_project_files", lambda: "\n".join(list_project_files(PROJECT_ROOT, limit=100)))


list_project_files_tool.metadata = {"humanchat_policy": _PROJECT_READ_POLICY}


@tool("read_project_file")
def read_project_file_tool(path: str) -> str:
    """Read a UTF-8 text file inside the HumanChat project."""
    return _run_project_tool("read_project_file", lambda: read_project_file(PROJECT_ROOT, path))


read_project_file_tool.metadata = {"humanchat_policy": _PROJECT_READ_POLICY}


@tool("search_project_text")
def search_project_text_tool(query: str) -> str:
    """Search for exact text inside UTF-8 files in the HumanChat project."""
    return _run_project_tool("search_project_text", lambda: _format_search_results(query))


search_project_text_tool.metadata = {"humanchat_policy": _PROJECT_READ_POLICY}


def _run_project_tool(tool_name: str, callback):
    try:
        return callback()
    except Exception as exc:
        logger.warning("Project tool failed: %s", tool_name, exc_info=True)
        return f"[tool_error] {tool_name}: {exc}"


def _format_search_results(query: str) -> str:
    matches = search_project_text(PROJECT_ROOT, query, limit=50)
    if not matches:
        return "未找到匹配内容。"
    return "\n".join(f"{item['path']}:{item['line']}: {item['text']}" for item in matches)
