"""Model-visible tool fields. The execution schema stays on the original tool."""

from copy import deepcopy

from langchain_core.utils.function_calling import convert_to_openai_tool


FILE_TOOLS = {"read", "write", "edit"}
FILE_ACCESS = {"read": "只读", "read_write": "读写（同时允许读取和写入）"}
NETWORK_ACCESS = "仅本次命令及其子进程可访问任意公网出站目标，不开放局域网、宿主机回环或外部入站"

PERMISSION_REQUEST = {
    "type": "object",
    "description": "只申请本次需要且现有权限不足的部分。无需额外权限时省略。",
    "additionalProperties": False,
    "minProperties": 1,
    "properties": {
        "filesystem": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "access", "reason"],
                "properties": {
                    "path": {"type": "string", "minLength": 1, "description": "最小必要范围的文件或目录绝对路径"},
                    "access": {"type": "string", "enum": list(FILE_ACCESS),
                               "description": "；".join(f"{k}：{v}" for k, v in FILE_ACCESS.items())},
                    "reason": {"type": "string", "minLength": 1, "description": "本次对此目标的操作和目的"},
                },
            },
        },
        "network": {
            "type": "object",
            "description": NETWORK_ACCESS,
            "additionalProperties": False,
            "required": ["reason"],
            "properties": {
                "reason": {"type": "string", "minLength": 1, "description": "本次为何联网，准备做什么"},
            },
        },
    },
}


def builtin_schema(tool) -> dict:
    schema = deepcopy(convert_to_openai_tool(tool))
    parameters = schema["function"]["parameters"]
    properties = parameters["properties"]
    if tool.name == "write":
        # The host supplies this from the approved call record, never from the model.
        properties.pop("write_operation", None)
    if tool.name in FILE_TOOLS:
        properties["purpose"] = {"type": "string", "minLength": 1, "description": "本次文件操作的具体目的，不代表授权"}
        parameters.setdefault("required", []).append("purpose")
        properties["path"]["description"] = (
            "目标文件路径。相对路径从会话工作目录解析。用户指定其他位置时提供含目录和文件名的完整绝对路径。"
        )
    if (tool.metadata or {}).get("supports_permission_request"):
        properties["permission_request"] = PERMISSION_REQUEST
    return schema


def model_schema(entry) -> dict:
    if entry.model_schema is not None:
        return entry.model_schema
    if entry.source == "builtin" and entry.name in FILE_TOOLS:
        return builtin_schema(entry.tool)
    return convert_to_openai_tool(entry.tool)
