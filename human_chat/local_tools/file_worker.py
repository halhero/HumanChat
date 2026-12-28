"""One JSON request on stdin, one JSON response on stdout. Runs inside MXC."""

import codecs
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
    mode = "x" if write_operation == "create" else "r+"
    try:
        with open(path, mode, encoding="utf-8", newline="") as stream:
            stream.write(content)
            if write_operation == "overwrite":
                stream.truncate()
    except FileNotFoundError as exc:
        raise FileOperationError("MISSING", "目标或上级目录不存在，未写入。") from exc
    except FileExistsError as exc:
        raise FileOperationError("EXISTS", "文件已存在。本次只获准新建，未覆盖该文件。") from exc
    except OSError as exc:
        raise FileOperationError("WRITE_FAILED", f"写入失败：{exc}。无法确认文件是否已修改，请先检查文件内容。") from exc
    return f"已{'新建' if mode == 'x' else '覆盖'}文件：{path}"


def _normal_form(text: str) -> tuple[str, str]:
    lines = [line.rstrip(" \t") for line in text.replace("\r\n", "\n").split("\n")]
    indent = os.path.commonprefix([line[:len(line) - len(line.lstrip(" \t"))] for line in lines if line])
    return "\n".join(line[len(indent):] for line in lines), indent


def _line_windows(text, old):
    # Keep positions in the original string; never map offsets from normalized text.
    lines = text.split("\n")
    length = old.count("\n") + int(not old.endswith("\n"))
    start = 0
    for i in range(len(lines) - length + 1):
        end = i + length
        if old.endswith("\n") and end == len(lines):
            break
        raw = "\n".join(lines[i:end])
        if old.endswith("\n"):
            raw += "\n"
        elif end < len(lines):
            raw = raw.removesuffix("\r")
        yield start, raw
        start += len(lines[i]) + 1


def _locate(text, old):
    if not old:
        raise FileOperationError("EMPTY_TEXT", "需要提供非空原文。")
    start = text.find(old)
    if start >= 0:
        if text.find(old, start + 1) != -1:
            raise FileOperationError("AMBIGUOUS", "原文有多处精确匹配，请补充上下文。")
        return start, start + len(old)

    expected, indent = _normal_form(old)
    if not expected.strip(" \n\t"):
        raise FileOperationError("TEXT_NOT_FOUND", "未找到原文。纯空白片段只能精确匹配，文件未修改。")
    match = None
    for start, raw in _line_windows(text, old):
        normalized, actual_indent = _normal_form(raw)
        if normalized == expected:
            if match is not None:
                raise FileOperationError("AMBIGUOUS", "原文有多处格式匹配，请补充上下文。")
            match = start, start + len(raw), actual_indent
    if match is not None:
        start, end, actual_indent = match
        if actual_indent != indent:
            line = text.count("\n", 0, start) + 1
            raise FileOperationError("INDENT_UNRESOLVED", f"第 {line} 行起唯一匹配，但整段缩进不同，未写入。请提供实际原文。")
        return start, end

    from rapidfuzz.distance import Levenshtein

    threshold = len(old) // 10
    candidates = []
    for line, (_, raw) in enumerate(_line_windows(text, old), 1):
        normalized, _ = _normal_form(raw)
        if Levenshtein.distance(expected, normalized, score_cutoff=threshold) <= threshold:
            candidates.append(f"第 {line} 行起：{raw}")
    if candidates:
        raise FileOperationError("SUGGESTIONS", "仅找到近似原文，未写入。请核实后重新提交：\n" + "\n".join(candidates))
    raise FileOperationError("TEXT_NOT_FOUND", "未找到原文，文件未修改。请重新读取并补充上下文。")


def _replacement(original: bytes, old_text: str, new_text: str) -> bytes:
    bom = codecs.BOM_UTF8 if original.startswith(codecs.BOM_UTF8) else b""
    text = original[len(bom):].decode("utf-8")
    start, end = _locate(text, old_text)
    if any(text[max(i - 1, 0):i + 1] == "\r\n" for i in (start, end)):
        raise FileOperationError("SPLIT_NEWLINE", "目标截断了 CRLF 换行，未写入。")
    first = text.find("\n")
    newline = "\r\n" if first > 0 and text[first - 1] == "\r" else "\n"
    inserted = new_text.replace("\r\n", "\n").replace("\n", newline).encode("utf-8")
    left = len(bom) + len(text[:start].encode("utf-8"))
    right = left + len(text[start:end].encode("utf-8"))
    updated = original[:left] + inserted + original[right:]
    if updated.startswith(codecs.BOM_UTF8) != bool(bom) or original.endswith(b"\n") != updated.endswith(b"\n"):
        raise FileOperationError("FORMAT_CHANGED", "无法保留 BOM 或文件末尾换行状态，未写入。")
    return updated


def edit(path: str, old_text: str, new_text: str) -> str:
    """替换指定 UTF-8 文件中唯一匹配的原文。近似匹配仅给出候选，不执行写入。"""
    try:
        with open(path, "r+b") as stream:
            updated = _replacement(stream.read(), old_text, new_text)
            stream.seek(0)
            stream.write(updated)
            stream.truncate()
    except OSError as exc:
        raise FileOperationError("EDIT_FAILED", f"编辑失败：{exc}。无法确认文件是否已修改，请先检查文件内容。") from exc
    return f"已替换一处原文：{path}"


OPERATIONS = {"read": read, "write": write, "edit": edit}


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
