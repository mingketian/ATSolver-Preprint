"""Compatibility entry point for the renamed final-native campaign audit."""

from __future__ import annotations

from agentic_solver.cli.postflight_final_native_campaign import main


if __name__ == "__main__":
    raise SystemExit(main())
