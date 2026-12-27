"""One JSON request on stdin, one JSON response on stdout. Runs inside MXC."""

import json
import os
import sys
import traceback
from itertools import islice
from pathlib import Path


MAX_ROWS = 2000
MAX_BYTES = 50 * 1024


class FileOperationError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _page(rows, offset, limit):
    lines = []
    size = 0
    for number, value in enumerate(islice(rows, offset - 1, None), offset):
        row = f"{number}: {value}"
        added = len(row.encode("utf-8")) + bool(lines)
        if len(lines) == limit or size + added > MAX_BYTES:
            # Include the continuation marker in the same byte budget. A displaced
            # line is returned whole on the next page, not counted as consumed.
            while lines:
                following = offset + len(lines)
                suffix = f"\n已返回 {offset}-{following - 1}，继续读取请使用 offset={following}"
                if size + len(suffix.encode("utf-8")) <= MAX_BYTES:
                    return "\n".join(lines) + suffix
                size -= len(lines.pop().encode("utf-8")) + 1
            raise FileOperationError("ROW_TOO_LARGE", "单项内容无法在本页完整返回，未拆分。")
        lines.append(row)
        size += added
    return "\n".join(lines)


def read(path: str, offset: int = 1, limit: int = MAX_ROWS) -> str:
    """读取 UTF-8 文本行或列出目录直接子项。offset 从 1 起，每页最多 2000 项且不超过 50 KiB。"""
    if offset < 1 or limit < 1:
        raise FileOperationError("INVALID_PAGE", "offset、limit 必须是正整数。")
    limit = min(limit, MAX_ROWS)
    target = Path(path)
    if target.is_dir():
        temp = Path(os.environ["TMPDIR"])
        with os.scandir(target) as entries:
            rows = sorted((not e.is_dir(), e.name) for e in entries if Path(e.path) != temp)
        return _page((name if is_file else name + "/" for is_file, name in rows), offset, limit)
    with target.open(encoding="utf-8-sig", newline="\n") as stream:
        return _page((line.removesuffix("\r\n").removesuffix("\n") for line in stream), offset, limit)


def write(path: str, content: str, write_operation: str = "") -> str:
    """在指定路径新建 UTF-8 文件，或在用户批准覆盖时替换文件全文。"""
    if write_operation not in {"create", "overwrite"}:
        raise FileOperationError("NO_OPERATION", "未确认新建或覆盖方式，未执行。")
    mode = "x" if write_operation == "create" else "w"
    try:
        with open(path, mode, encoding="utf-8", newline="") as stream:
            stream.write(content)
    except FileExistsError as exc:
        raise FileOperationError("EXISTS", "文件已存在。本次只获准新建，未覆盖该文件。") from exc
    except OSError as exc:
        raise FileOperationError("WRITE_FAILED", f"写入失败：{exc}。无法确认文件是否已修改，请先检查文件内容。") from exc
    return f"已{'新建' if mode == 'x' else '覆盖'}文件：{path}"


OPERATIONS = {"read": read, "write": write}


def main():
    os.environ["TEMP"] = os.environ["TMP"] = os.environ["TMPDIR"]
    try:
        request = json.load(sys.stdin)
        data = OPERATIONS[request["tool_name"]](**request["arguments"])
    except FileOperationError as exc:
        error = {"code": exc.code, "message": str(exc)}
    except UnicodeDecodeError:
        error = {"code": "INVALID_UTF8", "message": "文件不是有效的 UTF-8 文本，无法解码。"}
    except OSError as exc:
        error = {"code": "FILE_ERROR", "message": str(exc)}
    except Exception as exc:
        traceback.print_exc()
        error = {"code": "WORKER_ERROR", "message": f"文件操作失败：{exc}"}
    else:
        print(json.dumps({"success": True, "data": data, "error": None}, ensure_ascii=False))
        return 0
    print(json.dumps({"success": False, "data": None, "error": error}, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    sys.exit(main())
