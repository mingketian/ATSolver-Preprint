from __future__ import annotations

import json

from agentic_solver.tools import build_stage0_registry


def main() -> None:
    registry = build_stage0_registry()
    tools = [spec.model_dump(mode="json") for spec in registry.specs()]
    print(json.dumps({"tools": tools}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
