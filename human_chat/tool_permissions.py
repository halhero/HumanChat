"""Resolve local targets and compare single-call requests with the host policy."""

import ctypes
import os
import shutil
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import UUID

from human_chat.config import PROJECT_ROOT, Settings
from human_chat.memory.resources import memory_sidecar_path
from human_chat.session_workspace import workspace_root


_LEVELS = ("none", "read", "read_write")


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
    # Under these roots only the listed subtrees are in scope. No session enumeration.
    private_roots: tuple[tuple[Path, tuple[Path, ...]], ...] = ()
    allow_public_egress: bool = False
    public_egress: bool = False
    enumerate_only: tuple[Path, ...] = ()
    allow_win32k: bool = False

    def __post_init__(self):
        # BaseContainer allows a more specific child grant beneath a denied
        # parent. Never emit such exceptions beneath a mandatory prohibition.
        rules = merge_rules(self.rules)
        object.__setattr__(self, "rules", tuple(r for r in rules if not self.prohibited(r.path)))
        if any(self.prohibited(p) for p in self.enumerate_only):
            raise PermissionDenied("运行依赖与禁止路径冲突")

    def prohibited(self, target: Path) -> bool:
        return any(target.is_relative_to(p) for p in self.denied) or any(
            target.is_relative_to(root) and not any(target.is_relative_to(p) for p in allowed)
            for root, allowed in self.private_roots
        )

    def with_temp(self, directory: Path) -> "PermissionPolicy":
        bound = replace(self, rules=(*self.rules, PathRule(directory, "read_write")))
        if bound.rule_for(directory).access != "read_write":
            raise PermissionDenied("临时目录无法安全授权")
        return bound

    def rule_for(self, target: Path) -> PathRule:
        if self.prohibited(target):
            raise PermissionDenied(f"禁止访问：{target}")
        for rule in self.rules:
            if target.is_relative_to(rule.path):
                return rule
        return PathRule(Path(target.anchor), self.default_access,
                        "none" if self.default_access == "none" else "read_write")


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


def builtin_policy(settings: Settings, work_dir: Path, *, shell: bool, temp_dir: Path | None = None) -> PermissionPolicy:
    home = Path.home()
    denied = (*_protected_paths(settings), mcp_run_root())
    # Startup probes run outside the session tree and have no current session.
    sessions = workspace_root()
    if work_dir.parent != sessions:
        denied += (sessions,)
    policy = PermissionPolicy(
        rules=(PathRule(work_dir, "read_write" if shell else "read"),),
        denied=denied,
        default_access="read",
        private_roots=((work_dir.parent, (work_dir,)), (home.parent, (home, home.parent / "Public"))),
        allow_public_egress=shell,
        allow_win32k=shell,
    )
    return policy.with_temp(temp_dir) if temp_dir is not None else policy


_MCP_FOLDERS = (
    ("B4BFCC3A-DB2C-424C-B029-7FE99A87C641", "read"),         # Desktop
    ("FDD39AD0-238F-46AF-ADB4-6C85480369C7", "read"),         # Documents
    ("374DE290-123F-4565-9164-39C4925E467B", "read_write"),   # Downloads
)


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


def _python_dependencies(program: Path) -> tuple[list[Path], tuple[Path, ...]]:
    base = program.parent
    dependencies = []
    enumerate_only = ()
    # A Windows venv launcher uses pyvenv.cfg to find the base interpreter.
    venv = base.parent
    cfg = venv / "pyvenv.cfg"
    if base.name.lower() == "scripts" and cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip().lower() == "home":
                base = resolve_target(value.strip())
                break
        else:
            raise PermissionDenied("本地 MCP 的 pyvenv.cfg 缺少 home")
        dependencies.extend([cfg, venv / "Lib", base / "python.exe"])
        enumerate_only = (base,)
    if not (base / "Lib/encodings/__init__.py").is_file():
        raise PermissionDenied("无法确认本地 MCP 的 Python 运行库目录")
    dependencies.extend([base / "Lib", base / "DLLs"])
    for pattern in ("python3*.dll", "vcruntime*.dll", "zlib.dll"):
        dependencies.extend(path for path in base.glob(pattern) if path.is_file())
    # Conda keeps the native imports of _ssl, _hashlib and _ctypes outside DLLs.
    if (base / "conda-meta/history").is_file():
        for name in ("libssl-3-x64.dll", "libcrypto-3-x64.dll", "ffi.dll"):
            library = base / "Library/bin" / name
            if library.is_file():
                dependencies.append(library)
                # Windows checks the search directory before loading a DLL.
                # A venv already lists the base tree via its launcher rule.
                if not enumerate_only:
                    enumerate_only = (library.parent,)
    return dependencies, enumerate_only


def stdio_policy(settings: Settings, program: Path, temp: Path, *, npm: Path | None = None) -> PermissionPolicy:
    """Only executable dependencies and the three selected folders, never cwd or arguments."""
    home = Path.home()
    rules = []
    for folder_id, access in _MCP_FOLDERS:
        directory = _known_folder(folder_id)
        if directory is not None:
            rules.append(PathRule(directory, access, access))
    dependencies = [program]
    enumerate_only = ()
    if program.name.lower() == "python.exe":
        libraries, enumerate_only = _python_dependencies(program)
        dependencies.extend(libraries)
    if npm is not None:
        dependencies.append(npm)
        # npm's Windows shims look up node.exe again. Never let a service's
        # PATH (or an implicit current-directory lookup) grant directory listing.
        default_npx = shutil.which("npx.cmd", mode=os.F_OK)
        if default_npx and Path(default_npx).resolve().parent.samefile(program.parent):
            enumerate_only = (program.parent,)
    rules.extend(PathRule(path, "read", "read") for path in dependencies)
    policy = PermissionPolicy(
        rules=tuple(rules), default_access="none", public_egress=True,
        denied=(*_protected_paths(settings), workspace_root()),
        private_roots=((home.parent, (home,)), (mcp_run_root(), (temp,))),
        enumerate_only=enumerate_only,
        allow_win32k=True,
    )
    for path in dependencies:
        policy.rule_for(path)
        if path.resolve(strict=True) != path:
            raise PermissionDenied("无法限定本地 MCP 运行依赖链接的授权范围")
    return policy.with_temp(temp)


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


def permission_delta(base: PermissionPolicy, filesystem, network_reason: str | None = None) -> PermissionRequest:
    """Given structurally valid requests, compute all increments or reject this entire call."""
    if network_reason is not None and not base.allow_public_egress:
        raise PermissionDenied("此工具不允许联网")
    demands = {}
    for item in filesystem:
        path = resolve_target(item["path"])
        level, reasons = demands.get(path, ("none", []))
        reasons.append(item["reason"])
        demands[path] = max(level, item["access"], key=_LEVELS.index), reasons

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
