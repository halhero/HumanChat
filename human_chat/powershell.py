"""Match the approved PowerShell forms and pass an unchanged command to a selected interpreter."""

import base64
import os
import re
from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Language, Parser
import tree_sitter_powershell

from human_chat.tool_permissions import PermissionDenied, resolve_target


_LANGUAGE = Language(tree_sitter_powershell.language())
_VALUE = re.compile(r"""(?:'([^'\r\n]+)'|"([^"$\r\n]+)")""")
_LIST = ("get-childitem", "-literalpath")
_FIND = ("get-childitem", "-filter", "-literalpath", "-recurse")
_CONTENT = ("get-content", "-literalpath")
_SEARCH = ("select-string", "-literalpath", "-pattern", "-simplematch")
_PIPELINE = (("get-childitem", "-file", "-filter", "-literalpath", "-recurse"),
             ("select-string", "-pattern", "-simplematch"))


def _form(command):
    if [node.type for node in command.children] != ["command_name", "command_elements"]:
        return None
    name, elements = command.children
    args = {}
    pending = None
    for node in elements.children:
        token = node.text.decode()
        if node.type == "command_argument_sep" and token.isspace():
            continue
        if pending is None:
            if node.type != "command_parameter":
                return None
            key = token.lower()
            if key in args:
                return None
            args[key] = None
            if key not in ("-file", "-recurse", "-simplematch"):
                pending = key
        else:
            # Only quoted literals; no interpolation, arrays or parameter expressions.
            value = _VALUE.fullmatch(token)
            if node.type != "array_literal_expression" or not value:
                return None
            args[pending] = value[1] or value[2]
            pending = None
    if pending:
        return None
    return (name.text.decode().lower(), *sorted(args)), args.get("-literalpath")


def read_only_command(command: str, work_dir: Path) -> bool:
    if any(char in command for char in "\0\r\n" + chr(96) + "‘’“”"):
        return False
    root = Parser(_LANGUAGE).parse(command.strip().encode()).root_node
    if root.has_error:
        return False
    for kind in ("statement_list", "pipeline", "pipeline_chain"):
        if root.child_count != 1 or root.children[0].type != kind:
            return False
        root = root.children[0]
    kinds = [node.type for node in root.children]
    if kinds not in (["command"], ["command", "|", "command"]):
        return False
    parts = [_form(node) for node in root.named_children]
    if not all(parts):
        return False
    forms = tuple(form for form, _ in parts)
    if forms not in ((_LIST,), (_FIND,), (_CONTENT,), (_SEARCH,), _PIPELINE):
        return False
    try:
        resolve_target(parts[0][1], work_dir)
    except PermissionDenied:
        return False
    return True


@dataclass(frozen=True)
class PowerShell:
    executable: Path
    version: str

    def argv(self, command: str) -> list[str]:
        prefix = ("$env:TEMP=$env:TMPDIR; $env:TMP=$env:TMPDIR; "
                  "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); ")
        if self.version.startswith("5.1"):
            # Windows PowerShell can fall back to C:\ when the parent is private.
            # A process-local drive uses the granted directory, not its parent.
            prefix += ("$ProgressPreference='SilentlyContinue'; "
                       "New-PSDrive -Name HCWork -PSProvider FileSystem -Root ([Environment]::CurrentDirectory) "
                       "-ErrorAction Stop | Out-Null; Set-Location -LiteralPath 'HCWork:\\' -ErrorAction Stop; ")
        prefix += ("if ((Get-Location).ProviderPath.TrimEnd('\\') -ne [Environment]::CurrentDirectory.TrimEnd('\\')) "
                   "{ throw 'PowerShell workspace mismatch' }\n")
        encoded = base64.b64encode((prefix + command).encode("utf-16-le")).decode("ascii")
        return [str(self.executable), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]


def candidates():
    seen = set()
    for name, version in (("pwsh.exe", "7"), ("powershell.exe", "5.1")):
        for folder in os.get_exec_path():
            path = Path(folder.strip('"')) / name
            if path.is_absolute() and path not in seen and path.is_file():
                seen.add(path)
                yield PowerShell(path, version)
