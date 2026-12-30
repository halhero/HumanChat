"""A test-only operation with two independent paths, not a production tool."""

from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.tools import tool
from langgraph.func import task

from human_chat.builtin_presets import BuiltinDefaults, build_builtin_presets
from human_chat.local_tool_discovery import _bind_sandbox_entry
from human_chat.local_tools.file_ops import _claim_target
from human_chat.local_tools.preparation import prepared_builtin, request_codec
from human_chat.tool_permissions import PermissionDenied, builtin_policy, permission_delta, resolve_target
from human_chat.tool_registry import ToolPolicy, ToolRegistry
from human_chat.tool_schema import ModelFields, workspace_instructions
from tests.test_execution_calls import _call, _run


@tool
def pair(source: str, target: str):
    """Read a file and exclusively create another."""
    pytest.fail("unbound tool")


@task
def evaluate_pair(base, source, target):
    try:
        delta = permission_delta(base, [
            {"path": source, "access": "read", "reason": "读取源"},
            {"path": target, "access": "read_write", "reason": "新建目标"},
        ])
        if not Path(source).is_file() or Path(target).exists():
            raise PermissionDenied("需要普通源文件与不存在的目标")
        return {"additional": request_codec.dump_python(delta, mode="json")}
    except PermissionDenied as exc:
        return {"error": str(exc)}


@dataclass(frozen=True)
class PairSpec:
    defaults: BuiltinDefaults
    fields = ModelFields({}, (), (), {})
    policy = ToolPolicy()
    grant_scope = "single_file"

    def instructions(self, entries):
        return f"pair：读取源文件、独占新建目标，须确认。相对路径从工作目录解析。{workspace_instructions(self.defaults)}"

    def prepare(self, arguments, model_only, settings, work_dir, *, requires_confirmation):
        paths = {k: str(resolve_target(v, work_dir)) for k, v in arguments.items()}
        base = builtin_policy(settings, work_dir, defaults=self.defaults)
        return prepared_builtin(base, evaluate_pair(base, **paths).result(), requires_confirmation, paths)

    def review_rows(self, arguments, host_args, work_dir):
        return (("读取源文件", host_args["source"]), ("新建目标文件", host_args["target"]))

    def bound_paths(self, plan, arguments):
        paths = plan["host_args"]
        return ((paths["source"], "read"), (paths["target"], "read_write"))

    def recheck_after_approval(self, plan):
        plan["additional"].recheck_targets(file_tool=True)
        paths = plan["host_args"]
        if not Path(paths["source"]).is_file() or Path(paths["target"]).is_dir():
            raise PermissionDenied("输入已改变")

    def execute(self, executor, arguments, policy, work_dir):
        with _claim_target(Path(arguments["target"])):
            return executor.run(arguments, policy, work_dir)


@pytest.mark.parametrize("change", ["grant", "none", "target_alias", "source_alias", "source_directory", "target_directory"])
def test_two_bound_paths_and_operation_preconditions(tmp_path, change):
    files, shell = build_builtin_presets()
    if change != "grant":
        files = replace(files, workspace=shell.workspace)
    executor = Mock()
    executor.run.return_value = "ok"
    entry = _bind_sandbox_entry(pair, PairSpec(files), executor)
    params = entry.model_schema["function"]["parameters"]
    assert set(params["required"]) == set(params["properties"]) == {"source", "target"}
    work = tmp_path / "work"
    work.mkdir()
    src, dst = work / "in.txt", work / "out.txt"
    src.write_text("original")
    reviews = []

    def approve(review):
        reviews.append(review)
        assert "读取源文件" in repr(review) and "新建目标文件" in repr(review)
        assert ("本次文件授权" in repr(review)) == (change == "grant")
        if change == "target_alias":
            other = work / "other"
            other.write_text("unrelated")
            dst.hardlink_to(other)
        elif change == "source_alias":
            (work / "alias").hardlink_to(src)
        elif change == "source_directory":
            src.rename(work / "old")
            src.mkdir()
        elif change == "target_directory":
            dst.mkdir()
        else:
            src.write_text("updated")
        return "approve"

    calls = [_call("p", "pair", source=src.name, target=dst.name)]
    result, _ = _run(ToolRegistry([entry]), work, calls, approve)
    assert len(reviews) == 1
    if change in ("grant", "none"):
        assert result["p"].content == "ok"
        executor.run.assert_called_once()
        paths, policy, directory = executor.run.call_args.args
        assert paths == {"source": str(src), "target": str(dst)} and directory == work
        assert policy.rule_for(dst).access == "read_write"
    else:
        assert result["p"].status == "error"
        executor.run.assert_not_called()
