from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a Stage 1.5 benchmark output directory.")
    parser.add_argument("benchmark_dir")
    args = parser.parse_args(argv)
    benchmark_dir = Path(args.benchmark_dir)
    metrics_path = benchmark_dir / "metrics.json"
    oracle_path = benchmark_dir / "oracle.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    print(json.dumps({"metrics": metrics, "oracle_cases": len(oracle)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
