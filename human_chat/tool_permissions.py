"""Resolve local targets and compare single-call requests with the host policy."""

import ctypes
import os
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import UUID

from human_chat.builtin_presets import ACCESS_LEVELS as _LEVELS, AccessBand, BuiltinDefaults
from human_chat.config import PROJECT_ROOT, Settings
from human_chat.memory.resources import memory_sidecar_path
from human_chat.session_workspace import workspace_root


class PermissionDenied(ValueError):
    """A request cannot be made safe by asking for confirmation."""


def resolve_target(path: str, work_dir: Path | None = None) -> Path:
    """Only file tool arguments have a base directory; explicit grants must be absolute."""
    if not isinstance(path, str) or not path.strip() or "\0" in path:
        raise PermissionDenied("文件路径无效")
    target = Path(path)
    if not target.is_absolute():
        if work_dir is None or target.anchor:
            raise PermissionDenied(f"需要完整的本地绝对路径：{path}")
        target = work_dir / target
    if os.name == "nt":
        if target.drive.startswith("\\") or os.path.isreserved(target):
            raise PermissionDenied(f"不是可确定的本地文件路径：{target}")
        if ctypes.windll.kernel32.GetDriveTypeW(target.anchor) == 4:  # DRIVE_REMOTE
            raise PermissionDenied(f"不能申请映射的网络路径：{target}")
    return Path(os.path.normpath(target))


@dataclass(frozen=True)
class PathRule:
    path: Path
    access: str
    max_access: str = "read_write"


@dataclass(frozen=True)
class PermissionPolicy:
    rules: tuple[PathRule, ...]
    denied: tuple[Path, ...]
    default_access: str
    default_max_access: str
    temporary: AccessBand
    # Under these roots only the listed subtrees are in scope. No session enumeration.
    private_roots: tuple[tuple[Path, tuple[Path, ...]], ...] = ()
    allow_public_egress: bool = False
    public_egress: bool = False
    allow_win32k: bool = False

    def __post_init__(self):
        # BaseContainer allows a more specific child grant beneath a denied
        # parent. Never emit such exceptions beneath a mandatory prohibition.
        rules = merge_rules(self.rules)
        object.__setattr__(self, "rules", tuple(r for r in rules if not self.prohibited(r.path)))

    def prohibited(self, target: Path) -> bool:
        return any(target.is_relative_to(p) for p in self.denied) or any(
            target.is_relative_to(root) and not any(target.is_relative_to(p) for p in allowed)
            for root, allowed in self.private_roots
        )

    def with_temp(self, directory: Path) -> "PermissionPolicy":
        bound = replace(self, rules=(*self.rules, PathRule(directory, self.temporary.access, self.temporary.max_access)))
        if bound.rule_for(directory).access != "read_write":
            raise PermissionDenied("临时目录无法安全授权")
        return bound

    def rule_for(self, target: Path) -> PathRule:
        if self.prohibited(target):
            raise PermissionDenied(f"禁止访问：{target}")
        for rule in self.rules:
            if target.is_relative_to(rule.path):
                return rule
        return PathRule(Path(target.anchor), self.default_access, self.default_max_access)


def merge_rules(rules) -> tuple[PathRule, ...]:
    """Intersect identical boundaries; keep even equal-valued child boundaries."""
    merged = {}
    for rule in rules:
        path = resolve_target(str(rule.path))
        if _LEVELS.index(rule.access) > _LEVELS.index(rule.max_access):
            raise PermissionDenied(f"预设权限超过上限：{path}")
        other = merged.get(path, rule)
        merged[path] = PathRule(
            path,
            min(rule.access, other.access, key=_LEVELS.index),
            min(rule.max_access, other.max_access, key=_LEVELS.index),
        )
    return tuple(sorted(merged.values(), key=lambda r: (-len(r.path.parts), r.path)))


def _protected_paths(settings: Settings) -> tuple[Path, ...]:
    home = Path.home()
    local = Path(os.environ["LOCALAPPDATA"])
    protected = [
        PROJECT_ROOT / ".env", PROJECT_ROOT / "config", PROJECT_ROOT / "data",
        settings.mcp_config_path, settings.character_path, settings.session_dir,
        home / ".ssh", home / ".aws" / "credentials", home / ".azure",
        local / "Google/Chrome/User Data", local / "Microsoft/Edge/User Data",
        home / "AppData/Roaming/Mozilla/Firefox/Profiles",
        local / "Microsoft/Credentials", home / "AppData/Roaming/Microsoft/Credentials",
    ]
    if settings._dotenv_path is not None:
        protected.append(settings._dotenv_path)
    databases = (settings.memory_path, settings.checkpoint_path,
                 memory_sidecar_path(settings.memory_path, "search"),
                 memory_sidecar_path(settings.memory_path, "jobs"))
    for db in databases:
        protected.extend(Path(f"{db}{suffix}") for suffix in ("", "-wal", "-shm", "-journal"))
    return tuple(dict.fromkeys(Path(os.path.abspath(p)) for p in protected))


def mcp_run_root() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "HumanChat/mcp-runs"


_FOLDER_IDS = {
    "desktop": "B4BFCC3A-DB2C-424C-B029-7FE99A87C641",
    "documents": "FDD39AD0-238F-46AF-ADB4-6C85480369C7",
    "downloads": "374DE290-123F-4565-9164-39C4925E467B",
}


def _known_folder(folder_id: str) -> Path | None:
    result = ctypes.c_wchar_p()
    try:
        status = ctypes.windll.shell32.SHGetKnownFolderPath(
            UUID(folder_id).bytes_le, 0, None, ctypes.byref(result),
        )
        if status == 0 and result.value:
            directory = resolve_target(result.value)
            if directory.is_dir():
                return directory.resolve(strict=True)
        return None
    finally:
        ctypes.windll.ole32.CoTaskMemFree(result)


def _bound_path(path: Path) -> Path:
    # Keep missing suffixes such as the SQLite journal protected.
    return resolve_target(os.path.realpath(path, strict=os.path.ALLOW_MISSING))


def builtin_policy(settings: Settings, work_dir: Path, *, defaults: BuiltinDefaults) -> PermissionPolicy:
    home = Path.home()
    sessions = workspace_root()
    protected = (*_protected_paths(settings), mcp_run_root())
    if work_dir.parent != sessions:
        protected += (sessions,)
    private_roots = ((work_dir.parent, (work_dir,)), (home.parent, (home, home.parent / "Public")))
    rules = [PathRule(work_dir, defaults.workspace.access, defaults.workspace.max_access)]
    try:
        for root, exceptions in private_roots:
            if any(_bound_path(path) != path for path in (root, *exceptions)):
                raise PermissionDenied("无法安全绑定工作目录或用户目录")
        denied = set(protected)
        denied.update(_bound_path(path) for path in protected)
        for name, band in defaults.personal_folders():
            if band is None:
                continue
            path = _known_folder(_FOLDER_IDS[name])
            if path is None:
                raise PermissionDenied(f"无法确定预设目录：{name}")
            rules.append(PathRule(resolve_target(str(path)), band.access, band.max_access))
    except OSError as exc:
        raise PermissionDenied("无法确定本次调用的权限边界") from exc
    return PermissionPolicy(
        rules=tuple(rules), denied=tuple(sorted(denied)),
        default_access=defaults.ordinary.access, default_max_access=defaults.ordinary.max_access,
        temporary=defaults.temporary,
        private_roots=private_roots,
        allow_public_egress=defaults.allow_public_egress, public_egress=defaults.public_egress,
        allow_win32k=defaults.allow_win32k,
    )


def _check_account_access(path: Path, access: str, directory: bool) -> None:
    if os.name != "nt":
        if not os.access(path, os.R_OK | (os.W_OK if access == "read_write" else 0)):
            raise PermissionError
        return
    # Windows os.access ignores ACLs. OPEN_EXISTING never creates or truncates a target.
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_existing = kernel.CreateFileW
    open_existing.restype = wintypes.HANDLE
    open_existing.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                              wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    rights = 1  # FILE_READ_DATA or FILE_LIST_DIRECTORY
    if access == "read_write":
        rights |= 2  # FILE_WRITE_DATA or FILE_ADD_FILE
    handle = open_existing(str(path), rights, 7, None, 3, 0x02000000 if directory else 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.CloseHandle(wintypes.HANDLE(handle))


def _target_scope(target: Path, access: str) -> str:
    """Check the nearest existing ancestor without reading contents or creating anything."""
    existing = target
    try:
        while True:
            try:
                info = existing.stat()
                break
            except FileNotFoundError:
                if existing == existing.parent or existing.is_symlink() or existing.is_junction():
                    raise
                existing = existing.parent
        if existing.resolve(strict=True) != existing or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1):
            raise PermissionDenied(f"无法可靠限定链接或别名的范围：{target}")
        _check_account_access(existing, access, stat.S_ISDIR(info.st_mode))
        if existing != target:
            if not stat.S_ISDIR(info.st_mode):
                raise NotADirectoryError
            return "new"
        return "directory" if stat.S_ISDIR(info.st_mode) else "file"
    except OSError as exc:
        raise PermissionDenied(f"当前账号不能访问或无法确定目标：{target}") from exc


@dataclass(frozen=True)
class PathGrant:
    path: Path
    access: str
    reasons: tuple[str, ...]
    scope: str
    exceptions: tuple[Path, ...]


@dataclass(frozen=True)
class PermissionRequest:
    """Only the additional rights to be shown for this call, not an authorization."""

    filesystem: tuple[PathGrant, ...]
    network_reason: str | None

    def recheck_targets(self, *, file_tool: bool) -> None:
        """An approved file must not turn into a directory grant while waiting."""
        for grant in self.filesystem:
            scope = _target_scope(grant.path, grant.access)
            if file_tool:
                changed = scope == "directory" or (grant.scope == "file" and scope == "new")
            else:
                changed = grant.scope != "new" and scope != grant.scope
            if changed:
                raise PermissionDenied(f"审批后目标类型改变：{grant.path}")

    def apply_to(self, base: PermissionPolicy) -> PermissionPolicy:
        rules = {rule.path: rule for rule in base.rules}
        for grant in self.filesystem:
            rules[grant.path] = PathRule(grant.path, grant.access, base.rule_for(grant.path).max_access)
        return replace(base, rules=tuple(rules.values()),
                       public_egress=base.public_egress or self.network_reason is not None)


def _demands(filesystem):
    demands = {}
    for path, access, reason in filesystem:
        path = resolve_target(path)
        level, reasons = demands.get(path, ("none", []))
        reasons.append(reason)
        demands[path] = max(level, access, key=_LEVELS.index), reasons
    return demands


def validate_bound_policy(base, settings, work_dir, *, defaults, paths, additional) -> PermissionPolicy:
    current = builtin_policy(settings, work_dir, defaults=defaults)
    if current != base:
        raise PermissionDenied("本次调用的权限边界已改变")
    # A parent grant does not verify aliases in a separately requested child.
    checked = {g.path: g.access for g in additional.filesystem}
    for path, (access, _) in _demands((path, access, None) for path, access in paths).items():
        if path not in checked or _LEVELS.index(checked[path]) < _LEVELS.index(access):
            current.rule_for(path)
            _target_scope(path, access)
    return current


def permission_delta(base: PermissionPolicy, filesystem, network_reason: str | None = None) -> PermissionRequest:
    """Given structurally valid requests, compute all increments or reject this entire call."""
    if network_reason is not None and not base.allow_public_egress:
        raise PermissionDenied("此工具不允许联网")
    demands = _demands((item["path"], item["access"], item["reason"]) for item in filesystem)
    grants: dict[Path, PathGrant] = {}
    boundaries = {r.path for r in base.rules} | set(base.denied) | {root for root, _ in base.private_roots}
    for path in sorted(demands, key=lambda p: (len(p.parts), p)):
        access, reasons = demands[path]
        rule = base.rule_for(path)
        if _LEVELS.index(access) > _LEVELS.index(rule.max_access):
            raise PermissionDenied(f"申请超过权限上限：{path}")
        scope = _target_scope(path, access)
        # Inheritance stops at the closest independent preset, even if its level is identical.
        parent = next((p for p in path.parents if p in grants and p.is_relative_to(rule.path)), None)
        purposes = tuple(sorted(set(reasons)))
        if parent is not None and _LEVELS.index(grants[parent].access) >= _LEVELS.index(access):
            grant = grants[parent]
            grants[parent] = replace(grant, reasons=tuple(sorted(set(grant.reasons + purposes))))
            continue
        if _LEVELS.index(access) <= _LEVELS.index(rule.access):
            continue
        exceptions = tuple(sorted(p for p in boundaries if p != path and p.is_relative_to(path)))
        grants[path] = PathGrant(path, access, purposes, scope, exceptions)
    return PermissionRequest(tuple(grants.values()), None if base.public_egress else network_reason)
