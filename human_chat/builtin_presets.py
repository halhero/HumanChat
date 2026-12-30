"""Immutable declarations; bind session paths only when preparing a call."""

from dataclasses import dataclass

ACCESS_LEVELS = ("none", "read", "read_write")


@dataclass(frozen=True)
class AccessBand:
    access: str
    max_access: str

    def __post_init__(self):
        if ACCESS_LEVELS.index(self.access) > ACCESS_LEVELS.index(self.max_access):
            raise ValueError("预设权限超过上限")


@dataclass(frozen=True)
class BuiltinDefaults:
    ordinary: AccessBand
    workspace: AccessBand
    temporary: AccessBand
    allow_public_egress: bool
    public_egress: bool
    allow_win32k: bool
    # Inheritance creates no independent grant boundary.
    desktop: AccessBand | None = None
    documents: AccessBand | None = None
    downloads: AccessBand | None = None

    def __post_init__(self):
        if self.ordinary.access == "read_write":
            raise ValueError("不支持普通路径默认可写")

    def personal_folders(self):
        return (("desktop", self.desktop), ("documents", self.documents), ("downloads", self.downloads))


def build_builtin_presets() -> tuple[BuiltinDefaults, BuiltinDefaults]:
    read = AccessBand("read", "read_write")
    writable = AccessBand("read_write", "read_write")
    files = BuiltinDefaults(ordinary=read, workspace=read, temporary=writable,
                            allow_public_egress=False, public_egress=False, allow_win32k=False)
    shell = BuiltinDefaults(ordinary=read, workspace=writable, temporary=writable,
                            allow_public_egress=True, public_egress=False, allow_win32k=True)
    return files, shell
