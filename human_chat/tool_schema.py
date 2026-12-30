"""Model-visible tool fields. The execution schema stays on the original tool."""

from copy import deepcopy
from dataclasses import dataclass

from langchain_core.utils.function_calling import convert_to_openai_tool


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


@dataclass(frozen=True)
class ModelFields:
    extra: dict[str, dict]
    required: tuple[str, ...]
    hidden: tuple[str, ...]
    descriptions: dict[str, str]


def builtin_schema(tool, fields: ModelFields) -> dict:
    schema = deepcopy(convert_to_openai_tool(tool))
    parameters = schema["function"]["parameters"]
    properties = parameters["properties"]
    required = [key for key in parameters.get("required", ()) if key not in fields.hidden]
    for key in fields.hidden:
        properties.pop(key, None)
    properties.update(deepcopy(fields.extra))
    for key, description in fields.descriptions.items():
        properties[key]["description"] = description
    parameters["required"] = [*required, *fields.required]
    return schema


def model_schema(entry) -> dict:
    if entry.model_schema is not None:
        return entry.model_schema
    if entry.builtin is not None:
        return builtin_schema(entry.tool, entry.builtin.fields)
    return convert_to_openai_tool(entry.tool)


_LEVEL_TEXT = {"none": "不可访问", "read": "只读", "read_write": "可读写"}
_FOLDER_TEXT = {"desktop": "桌面", "documents": "文档", "downloads": "下载"}


def workspace_instructions(defaults):
    if defaults.workspace.access == defaults.ordinary.access == "read":
        return "默认只读，包括会话工作目录"
    return (f"默认{_LEVEL_TEXT[defaults.workspace.access]}会话工作目录，"
            f"其他位置默认{_LEVEL_TEXT[defaults.ordinary.access]}")


def directory_instructions(defaults):
    lines = []
    if defaults.workspace.max_access != "read_write" or defaults.ordinary.max_access != "read_write":
        lines.append(f"工作目录上限{_LEVEL_TEXT[defaults.workspace.max_access]}，"
                     f"普通路径上限{_LEVEL_TEXT[defaults.ordinary.max_access]}。")
    for key, band in defaults.personal_folders():
        if band is not None:
            lines.append(f"{_FOLDER_TEXT[key]}目录默认{_LEVEL_TEXT[band.access]}，上限{_LEVEL_TEXT[band.max_access]}。")
    if lines:
        lines.append("同址权限取交集，嵌套按最近规则。")
    return "".join(lines)


def builtin_instructions(entries, work_dir) -> str:
    groups = {}
    for entry in entries:
        spec = entry.builtin
        if spec is not None:
            defaults = spec.defaults
            visible = (defaults.ordinary, defaults.workspace, defaults.personal_folders(),
                       defaults.public_egress, defaults.allow_public_egress)
            groups.setdefault((type(spec), visible), []).append(entry)
    lines = [f"当前会话工作目录：{work_dir}"]
    if groups:
        common = all(ordinary.max_access == workspace.max_access == "read_write"
                     and not any(band for _, band in folders)
                     for _, (ordinary, workspace, folders, _, _) in groups)
        ceiling = "禁止项以外的本地路径最高可按次申请读写，" if common else "可申请范围受目录上限限制，"
        lines.append(
            "以下权限仅适用于列出的内置工具。默认可读取当前系统用户可读的本地文件、列举可访问目录。"
            "禁止访问其他会话目录、HumanChat 内部配置和持久化数据、凭证路径及其他用户的私人目录。"
            "禁止项和系统账号权限不能通过授权突破。每次调用的独立临时目录可读写。"
            f"{ceiling}获批权限不延续到下次；无需扩权也可能需要操作审批。"
        )
    for group in groups.values():
        spec = group[0].builtin
        lines.append(spec.instructions(group) + directory_instructions(spec.defaults))
    return "\n".join(lines) + "\n"
