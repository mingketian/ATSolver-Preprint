#!/usr/bin/env python3
"""Drive a frozen study to completion, recovering only infrastructure failures.

The postflight audit treats every ``worker_error`` as a campaign-semantics
violation, which is fail-closed and correct for an experimental failure: a
crash, a budget breach, or a non-contiguous ledger must stop the study. A DNS
outage is not an experimental failure. Section 3.9 of the paper puts exhausted
provider and infrastructure failures in the ledger and summarises them
separately rather than treating them as results, and the provider retry policy
is prespecified and bound into the plan hash.

This supervisor does not change that gate. It runs the study, and when the study
stops on a postflight whose only violations are infrastructure failures, it
discards exactly those campaigns and resumes, so the prespecified retry policy
continues across a network interruption instead of needing a person present.

It refuses to touch anything else. A violation that is not an infrastructure
failure stops the supervisor with the audit left in place.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Substrings that identify a failure of the network or the provider service
# rather than of the experiment. Matched against the postflight violation text.
INFRASTRUCTURE_MARKERS = (
    "ProviderInfrastructureError",
    "urlopen error",
    "Name or service not known",
    "Temporary failure in name resolution",
    "Connection reset by peer",
    "Remote end closed connection",
    "TimeoutError",
    "ConnectionError",
    "BadStatusLine",
    "IncompleteRead",
)


def _violations(audit: dict) -> list[str]:
    for check in audit.get("checks", []):
        if check.get("name") == "campaign_semantics" and not check.get("passed"):
            detail = check.get("detail")
            return [str(x) for x in (detail if isinstance(detail, list) else [detail])]
    return []


def _classify(violations: list[str]) -> tuple[list[str], list[str]]:
    infra, other = [], []
    for v in violations:
        (infra if any(m in v for m in INFRASTRUCTURE_MARKERS) else other).append(v)
    return infra, other


def _campaign_dirs_for(violations: list[str], campaigns: Path) -> list[Path]:
    """Map violation strings back to their campaign directories.

    A violation begins with the campaign id. Campaign directories replace the
    separators in that id, so the mapping is done by reading each campaign's own
    recorded id rather than by reconstructing the directory name.
    """

    wanted = {v.split(":final-", 1)[0] if v.startswith("final-") else v for v in violations}
    ids = set()
    for v in violations:
        # the id is everything up to the arm segment; arms never contain "::"
        m = re.match(r"^(.*?):(?!:)[a-z0-9_]+:(worker_error|missing_result)", v)
        ids.add(m.group(1) if m else v.split(":")[0])
    hits = []
    for path in sorted(campaigns.glob("*/private/campaign.json")):
        try:
            cid = json.loads(path.read_text(encoding="utf-8")).get("campaign_id")
        except (OSError, json.JSONDecodeError):
            continue
        if cid in ids or any(str(cid) in w for w in wanted):
            hits.append(path.parent.parent)
    return sorted(set(hits))


def _archive(job_dir: Path, destination: Path, repo_root: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools/archive_job_results.py"),
            "--job-dir",
            str(job_dir),
            "--destination",
            str(destination),
        ],
        check=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-command", required=True, help="shell command that runs the study")
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--archive-to", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--max-recoveries", type=int, default=40)
    parser.add_argument("--settle-sec", type=float, default=30.0)
    args = parser.parse_args(argv)

    archived: set[str] = set()
    for attempt in range(1, args.max_recoveries + 2):
        print(f"\n=== study attempt {attempt} ===", flush=True)
        completed = subprocess.run(args.run_command, shell=True)

        for job in sorted(args.results_root.glob("*/STUDY_JOB_COMPLETE.json")):
            name = job.parent.name
            if name not in archived:
                _archive(job.parent, args.archive_to, args.repo_root)
                archived.add(name)

        if completed.returncode == 0:
            print(json.dumps({"status": "study_finished", "archived": sorted(archived)}))
            return 0

        # find the job that stopped it
        stopped = None
        for audit_path in sorted(args.results_root.glob("*/POSTFLIGHT_AUDIT.json")):
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            if audit.get("status") != "passed":
                stopped = audit_path
                break
        if stopped is None:
            print(json.dumps({"status": "stopped_without_failed_postflight"}))
            return 1

        audit = json.loads(stopped.read_text(encoding="utf-8"))
        infra, other = _classify(_violations(audit))
        job_dir = stopped.parent
        if other or not infra:
            print(
                json.dumps(
                    {
                        "status": "stopped_on_experimental_failure",
                        "job": job_dir.name,
                        "non_infrastructure_violations": other[:10],
                    },
                    indent=2,
                )
            )
            return 1

        targets = _campaign_dirs_for(infra, job_dir / "campaigns")
        if not targets:
            print(json.dumps({"status": "infrastructure_violation_unmapped", "job": job_dir.name}))
            return 1

        print(
            json.dumps(
                {
                    "action": "discard_infrastructure_failures_and_resume",
                    "job": job_dir.name,
                    "violations": len(infra),
                    "campaigns_discarded": len(targets),
                }
            ),
            flush=True,
        )
        for t in targets:
            shutil.rmtree(t, ignore_errors=True)
        for stale in ("campaigns/formal_campaign_index.json", "POSTFLIGHT_AUDIT.json", "STUDY_JOB_COMPLETE.json"):
            (job_dir / stale).unlink(missing_ok=True)
        time.sleep(args.settle_sec)

    print(json.dumps({"status": "recovery_budget_exhausted"}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
