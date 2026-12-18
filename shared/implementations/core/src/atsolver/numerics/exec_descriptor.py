from __future__ import annotations

import atexit
import os
import sys
import warnings
from pathlib import Path


_F_GETPATH = 50
_MAXPATHLEN = 1024

_PIN_DIRECTORY_NAME = ".autopcg-exec-pin"

_pins: dict[tuple[int, int], str] = {}
_degraded: set[tuple[int, int]] = set()


def _darwin_path_of(descriptor: int) -> str:
    import fcntl

    filled = fcntl.fcntl(descriptor, _F_GETPATH, b"\x00" * _MAXPATHLEN)
    return os.fsdecode(filled.split(b"\x00", 1)[0])


def _remove_pin(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _link_pin(descriptor: int, key: tuple[int, int]) -> str | None:
    source = _darwin_path_of(descriptor)
    if not source:
        return None
    source_parent = Path(source).parent
    directory = source_parent.parent / _PIN_DIRECTORY_NAME
    pin = directory / f"{key[0]}-{key[1]}-{os.getpid()}"
    try:
        directory.mkdir(mode=0o700, exist_ok=True)
        if pin.exists():
            pin.unlink()
        os.link(source, pin)
    except OSError:
        return None
    try:
        linked = os.stat(pin, follow_symlinks=False)
    except OSError:
        _remove_pin(str(pin))
        return None
    if (linked.st_dev, linked.st_ino) != key:
        _remove_pin(str(pin))
        return None
    atexit.register(_remove_pin, str(pin))
    return str(pin)


def exec_path_for_descriptor(descriptor: int) -> str:

    if sys.platform != "darwin":
        return f"/proc/self/fd/{descriptor}"
    info = os.fstat(descriptor)
    key = (info.st_dev, info.st_ino)
    cached = _pins.get(key)
    if cached is not None and os.path.exists(cached):
        return cached
    pinned = _link_pin(descriptor, key)
    if pinned is not None:
        _pins[key] = pinned
        _degraded.discard(key)
        return pinned
    path = _darwin_path_of(descriptor)
    if key not in _degraded:
        _degraded.add(key)
        warnings.warn(
            "cannot hard-link a launch pin for "
            f"{path}; executing it by path instead, so the descriptor binding "
            "does not protect this launch. A writable directory beside the "
            "executable restores it.",
            RuntimeWarning,
            stacklevel=2,
        )
    return path
