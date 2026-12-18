from __future__ import annotations

import os
from pathlib import Path

from agentic_linear_solver import exec_descriptor


def test_darwin_pin_preserves_prefix_lib_layout(tmp_path: Path, monkeypatch) -> None:
    prefix = tmp_path / "runtime"
    executable = prefix / "bin" / "python"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"test executable inode")
    executable.chmod(0o755)

    descriptor = os.open(executable, os.O_RDONLY)
    try:
        monkeypatch.setattr(exec_descriptor.sys, "platform", "darwin")
        monkeypatch.setattr(
            exec_descriptor,
            "_darwin_path_of",
            lambda _descriptor: str(executable),
        )
        pinned = Path(exec_descriptor.exec_path_for_descriptor(descriptor))
        assert pinned.parent == prefix / ".autopcg-exec-pin"
        assert pinned.parent.parent / "lib" == prefix / "lib"
        source_stat = os.fstat(descriptor)
        pinned_stat = pinned.stat()
        assert (pinned_stat.st_dev, pinned_stat.st_ino) == (
            source_stat.st_dev,
            source_stat.st_ino,
        )
    finally:
        os.close(descriptor)
