"""Policy calculation only. No command execution or real user approvals."""

import os
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from human_chat.builtin_presets import AccessBand, build_builtin_presets
from human_chat.config import Settings
from human_chat.tool_permissions import (
    PathRule, PermissionDenied, builtin_policy, merge_rules, permission_delta, resolve_target,
)


FILE, SHELL = build_builtin_presets()


def _ask(path, mode="read_write", why="导出"):
    return {"path": str(path), "access": mode, "reason": why}


@pytest.fixture
def workspace(tmp_path):
    work = tmp_path / "sessions" / "current"
    work.mkdir(parents=True)
    return work


def test_file_and_command_share_target_but_not_defaults(workspace, tmp_path):
    temp = workspace / "temp"
    target = resolve_target("sub/../report", workspace)
    assert target == workspace / "report"
    for shell in (False, True):
        base = builtin_policy(Settings(), workspace, defaults=SHELL if shell else FILE).with_temp(temp)
        assert base.rule_for(temp / "output").access == "read_write"
        assert base.rule_for(tmp_path / "outside").access == "read"
        assert not permission_delta(base, [_ask(target, "read")]).filesystem
        request = permission_delta(base, [_ask(target)])
        assert request.apply_to(base).allow_win32k is shell
        if shell:
            assert not request.filesystem
            assert base.rule_for(target).access == "read_write"
        else:
            [grant] = request.filesystem
            assert grant.path == target and grant.scope == "new"
            assert request.apply_to(base).rule_for(target.parent).access == "read"
            assert base.rule_for(target).access == "read"
            with pytest.raises(PermissionDenied, match="联网"):
                permission_delta(base, [], "query")
        assert not target.exists()
    for path in ("other", " ", r"\\remote\share\file", "C:relative", r"\relative", "another:stream"):
        with pytest.raises(PermissionDenied):
            resolve_target(path)


def test_inheritance_does_not_create_a_read_only_boundary(workspace, tmp_path, monkeypatch):
    import human_chat.tool_permissions as permissions

    monkeypatch.setattr(permissions, "_known_folder", lambda _: pytest.fail("inherited directory lookup"))
    parent = tmp_path / "reports"
    docs = parent / "Documents"
    docs.mkdir(parents=True)
    base = builtin_policy(Settings(), workspace, defaults=SHELL)
    assert base.rule_for(workspace).access == "read_write"
    inherited = permission_delta(base, [_ask(parent)])
    assert docs not in inherited.filesystem[0].exceptions
    assert inherited.apply_to(base).rule_for(docs / "file").access == "read_write"

    paths = {"documents": workspace, "downloads": docs}
    monkeypatch.setattr(permissions, "_known_folder",
                        {permissions._FOLDER_IDS[k]: v for k, v in paths.items()}.get)
    explicit = builtin_policy(Settings(), workspace, defaults=replace(
        SHELL, downloads=SHELL.ordinary, documents=SHELL.ordinary,
    ))
    assert explicit.rule_for(workspace).access == "read"
    restricted = permission_delta(explicit, [_ask(parent)])
    assert docs in restricted.filesystem[0].exceptions
    assert restricted.apply_to(explicit).rule_for(docs / "file").access == "read"


def test_only_explicit_documents_ceiling_changes(workspace, tmp_path, monkeypatch):
    import human_chat.tool_permissions as permissions

    downloads = tmp_path / "downloads"
    downloads.mkdir()
    paths = {"documents": workspace, "downloads": downloads}
    monkeypatch.setattr(permissions, "_known_folder",
                        {permissions._FOLDER_IDS[k]: v for k, v in paths.items()}.get)
    limited = replace(SHELL, documents=AccessBand("read", "read"), downloads=SHELL.ordinary)
    current = builtin_policy(Settings(), workspace, defaults=limited)
    with pytest.raises(PermissionDenied, match="超过"):
        permission_delta(current, [_ask(workspace / "out")])
    assert permission_delta(current, [_ask(downloads / "out")]).filesystem
    with pytest.raises(PermissionDenied, match="desktop"):
        builtin_policy(Settings(), workspace, defaults=replace(limited, desktop=SHELL.ordinary))
    with pytest.raises(ValueError, match="普通路径"):
        replace(SHELL, ordinary=SHELL.workspace)


def test_intersection_nearest_rule_and_child_exception(workspace, tmp_path):
    folder = tmp_path / "reports"
    folder.mkdir()
    branch = folder / "restricted"
    file = branch / "a.txt"
    rules = [PathRule(folder, "read_write"), PathRule(folder / "x" / "..", "read"),
             PathRule(branch, "read"), PathRule(file, "read_write"), PathRule(file, "read", "read")]
    base = replace(builtin_policy(Settings(), workspace, defaults=SHELL), rules=merge_rules(rules))
    assert base.rules == merge_rules(reversed(rules))
    assert base.rule_for(file) == PathRule(file, "read", "read")
    assert base.rule_for(tmp_path / "reports-backup").path != folder
    with pytest.raises(PermissionDenied, match="超过"):
        merge_rules([PathRule(file, "read_write", "read")])
    with pytest.raises(PermissionDenied, match="a.txt"):
        permission_delta(base, [_ask(folder), _ask(file)])

    child = branch / "b"
    demand = [_ask(folder), _ask(folder / "normal", why="汇总"), _ask(folder / "input", "read", "对照"),
              _ask(child, "read", "核实"), _ask(child)]
    request = permission_delta(base, demand)
    assert request == permission_delta(base, reversed(demand))
    parent, nested = request.filesystem
    assert parent.path == folder and parent.scope == "directory" and branch in parent.exceptions
    assert set(parent.reasons) == {"导出", "汇总", "对照"}
    assert nested.path == child and set(nested.reasons) == {"核实", "导出"}
    effective = request.apply_to(base)
    assert effective.rule_for(folder / "normal").access == "read_write"
    assert effective.rule_for(child).access == "read_write"
    assert effective.rule_for(branch / "other").access == "read"
    assert effective.rule_for(file).max_access == "read"


def test_protected_subtrees_cannot_be_overridden(workspace, tmp_path):
    folder = tmp_path / "reports"
    folder.mkdir()
    secret = folder / "private.sqlite"
    settings = Settings(memory_path=secret)
    for shell in (False, True):
        base = builtin_policy(settings, workspace, defaults=SHELL if shell else FILE)
        request = permission_delta(base, [_ask(folder)])
        assert secret in request.filesystem[0].exceptions
        effective = request.apply_to(base)
        for path in (secret, folder / "private.search.sqlite", folder / "private.jobs.sqlite",
                     folder / "private.jobs.sqlite-wal", Path(f"{secret}-wal"),
                     workspace.parent / "other" / "temp", settings.mcp_config_path,
                     Path.home() / ".ssh" / "key", Path.home().parent / "another" / "data"):
            with pytest.raises(PermissionDenied):
                permission_delta(base, [_ask(folder), _ask(path, "read")])
            with pytest.raises(PermissionDenied):
                effective.rule_for(path)


def test_account_denial_and_ambiguous_file_stop_before_grant(workspace, tmp_path, monkeypatch):
    base = builtin_policy(Settings(), workspace, defaults=SHELL)
    file = tmp_path / "normal"
    file.touch()
    if os.name == "nt":
        file.chmod(stat.S_IREAD)
        try:
            assert not permission_delta(base, [_ask(file, "read")]).filesystem
            with pytest.raises(PermissionDenied, match="账号"):
                permission_delta(base, [_ask(file)])
        finally:
            file.chmod(stat.S_IWRITE)
    other = tmp_path / "link"
    other.hardlink_to(file)
    with pytest.raises(PermissionDenied, match="链接"):
        permission_delta(base, [_ask(other)])

    def deny(*args):
        raise PermissionError

    monkeypatch.setattr("human_chat.tool_permissions._check_account_access", deny)
    with pytest.raises(PermissionDenied, match="账号"):
        permission_delta(base, [_ask(tmp_path / "new")])


def test_parallel_grants_do_not_change_base_or_siblings(workspace, tmp_path):
    base = builtin_policy(Settings(), workspace, defaults=SHELL)
    a, b = tmp_path / "a", tmp_path / "b"

    def approve(path):
        return permission_delta(base, [_ask(path)], "download" if path == a else None).apply_to(base)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(approve, (a, b))
    assert first.public_egress and not second.public_egress and not base.public_egress
    for path, other, policy in [(a, b, first), (b, a, second)]:
        assert policy.rule_for(path).access == "read_write"
        assert policy.rule_for(other).access == base.rule_for(path).access == "read"
