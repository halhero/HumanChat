"""Tool review result text and redaction for user-facing arguments."""

import re


# 匹配的是参数“键”而不是值。先把空格、点号、连字符等分隔形式归一化，再判断
# 常见凭据词，可覆盖 api-key、api_key、auth.token 等常用命名方式。
SENSITIVE_KEY_PATTERN = re.compile(
    r"(^|_)(authorization|cookie|credential|password|secret|token|api_key|access_key)($|_)",
    re.IGNORECASE,
)


TOOL_UNAVAILABLE = "工具不可用，未执行。"
LEGACY_SOURCE_REASON = "旧审批未记录工具来源"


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
