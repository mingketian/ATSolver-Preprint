from __future__ import annotations

import argparse
import json

from agentic_solver.config import load_provider_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Check provider configuration.")
    parser.add_argument("--provider", default=None, help="Provider name. Stage 0 supports fake.")
    args = parser.parse_args()
    settings = load_provider_settings(args.provider)
    print(json.dumps(settings.__dict__, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
