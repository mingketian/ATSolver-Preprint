"""Summarize execution-grounded tuning transitions from a private campaign."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from agentic_solver.formal_protocol.schemas import FormalCampaignResult
from agentic_solver.formal_protocol.tuning_analysis import analyze_formal_tuning


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    campaign = FormalCampaignResult.model_validate_json(args.campaign.read_text(encoding="utf-8"))
    analysis = analyze_formal_tuning(campaign)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "formal_tuning_analysis.json").write_text(
        analysis.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(
        args.output_dir / "formal_tuning_arm_summary.csv",
        [row.model_dump(mode="json") for row in analysis.arm_summaries],
    )
    _write_csv(
        args.output_dir / "formal_tuning_transitions.csv",
        [row.model_dump(mode="json") for row in analysis.transitions],
    )
    print(
        json.dumps(
            {
                "campaign_id": analysis.campaign_id,
                "arm_count": len(analysis.arm_summaries),
                "transition_count": len(analysis.transitions),
                "output_dir": str(args.output_dir),
            },
            sort_keys=True,
        )
    )
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
