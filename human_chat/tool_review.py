"""Public tool display safeguards."""

import re

from human_chat.tool_schema import FILE_ACCESS, NETWORK_ACCESS


# 匹配的是参数“键”而不是值。先把空格、点号、连字符等分隔形式归一化，再判断
# 常见凭据词，可覆盖 api-key、api_key、auth.token 等常用命名方式。
SENSITIVE_KEY_PATTERN = re.compile(
    r"(^|_)(authorization|cookie|credential|password|secret|token|api_key|access_key)($|_)",
    re.IGNORECASE,
)


TOOL_UNAVAILABLE = "工具不可用，未执行。"


def redact_tool_arguments(value):
    """递归复制参数结构，并替换名称疑似凭据的字段值。"""

    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if SENSITIVE_KEY_PATTERN.search(_normalize_key(str(key)))
                else redact_tool_arguments(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_tool_arguments(item) for item in value]
    return value


def _normalize_key(value: str) -> str:
    """把不同参数键命名风格转换成敏感词正则可识别的形式。"""

    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_")

def grant_review_rows(delta, grant_scope):
    rows = []
    scope = {"file": "该文件", "directory": "该目录及其子项", "new": "该新路径（若为目录则含其子项）"}
    for grant in delta.filesystem:
        target = "仅该文件" if grant_scope == "single_file" else scope[grant.scope]
        rows.append(("本次文件授权", f"{grant.path}，{target}，{FILE_ACCESS[grant.access]}"))
        if grant.exceptions:
            rows.append(("保留独立限制", "、".join(map(str, grant.exceptions))))
        if grant_scope == "requested":
            rows.append(("用途", "；".join(grant.reasons)))
    if delta.network_reason:
        rows.extend([("本次联网", NETWORK_ACCESS + "。可读的本地资料也可能被发送到外部。"),
                     ("联网用途", delta.network_reason)])
    return tuple(rows)
