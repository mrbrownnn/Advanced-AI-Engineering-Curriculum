"""Provided. A directory with faults that you can switch on. It writes real files."""
from __future__ import annotations

import pathlib


class Killed(Exception):
    """The process died."""


class Disk:
    """kill_at: the n-th write from now (0 = the next one) is cut in half, and then Killed is raised.
    flip_at: the n-th write from now stores one wrong bit and reports success."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.kill_at: int | None = None
        self.flip_at: int | None = None

    def write(self, name: str, data: bytes) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        kill, flip = self.kill_at == 0, self.flip_at == 0
        self.kill_at = None if self.kill_at is None else self.kill_at - 1
        self.flip_at = None if self.flip_at is None else self.flip_at - 1
        if flip:
            at = min(len(data) - 1, len(data) // 2 | 6)     # in a float64 this bit doubles or halves the value
            data = data[:at] + bytes([data[at] ^ 0x10]) + data[at + 1:]
        path.write_bytes(data[:len(data) // 2] if kill else data)
        if kill:
            raise Killed(name)

    def read(self, name: str) -> bytes:
        return (self.root / name).read_bytes()

    def names(self) -> list[str]:
        """Every file, as "folder/file", sorted."""
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
