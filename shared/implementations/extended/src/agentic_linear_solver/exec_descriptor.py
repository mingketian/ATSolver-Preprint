"""Execute the inode behind an already-verified file descriptor.

Every native launch follows the same pattern: open the executable, verify its
identity through the descriptor (regular file, expected size, expected sha256),
then execute *that descriptor* rather than the path it came from. Executing the
descriptor closes the window in which the path could be repointed at a different
file between verification and exec.

Linux exposes descriptors as ``/proc/self/fd/N`` and can execute them directly.
macOS has neither ``/proc`` nor ``fexecve``, and its ``/dev/fd/N`` entries refuse
``exec`` with ``EACCES``. The equivalent there is a hard link: a second name for
the *same inode*, created in a private directory and checked against the
descriptor before use. Repointing the original path cannot affect what the hard
link executes.

Where no hard link can be made -- an executable on a read-only volume, or on a
different filesystem from any writable directory -- the call falls back to the
descriptor's current path and warns, since that launch is no longer protected by
the descriptor binding.
"""

from __future__ import annotations

import atexit
import os
import sys
import warnings
from pathlib import Path

__all__ = ["exec_path_for_descriptor"]

# <sys/fcntl.h>: return the full path of the fd.  Darwin only.
_F_GETPATH = 50
_MAXPATHLEN = 1024

_PIN_DIRECTORY_NAME = ".autopcg-exec-pin"

_pins: dict[tuple[int, int], str] = {}
_degraded: set[tuple[int, int]] = set()


def _darwin_path_of(descriptor: int) -> str:
    import fcntl

    # fcntl() returns the filled buffer rather than mutating the argument.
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
    # Keep the pin on the same filesystem while preserving the executable's
    # common @loader_path/../lib layout. A pin nested under ``bin`` changes that
    # lookup to ``bin/lib`` and breaks relocatable CPython/native installations.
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
        # The path moved between F_GETPATH and link(); the pin names the wrong
        # inode and must not be executed.
        _remove_pin(str(pin))
        return None
    atexit.register(_remove_pin, str(pin))
    return str(pin)


def exec_path_for_descriptor(descriptor: int) -> str:
    """Return a path that executes the inode ``descriptor`` currently holds."""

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
        # Say so rather than quietly executing a path: the inode binding this
        # package relies on was not obtained for this executable.
        warnings.warn(
            "cannot hard-link a launch pin for "
            f"{path}; executing it by path instead, so the descriptor binding "
            "does not protect this launch. A writable directory beside the "
            "executable restores it.",
            RuntimeWarning,
            stacklevel=2,
        )
    return path
