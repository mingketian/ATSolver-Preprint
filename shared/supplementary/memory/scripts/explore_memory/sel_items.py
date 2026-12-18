#!/usr/bin/env python3
"""Replay items for the selected configuration of every finished search (key = search task id).

Usage: sel_items.py OUT.json RUNDIR [RUNDIR ...]   (skips searches with no selected configuration and items already in OUT)
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def main() -> int:
    out = Path(sys.argv[1])
    items = json.loads(out.read_text()) if out.exists() else []
    have = {it["key"] for it in items}
    for r in sys.argv[2:]:
        for f in sorted(glob.glob(str(Path(r) / "**" / "search.json"), recursive=True)):
            row = json.loads(Path(f).read_text())
            tid = Path(f).parent.name
            sha = row.get("selected_action_sha256")
            if not sha or tid in have:
                continue
            p = next(p for p in row["search"]["result"]["private_proposals"] if p["proposal_sha256"] == sha)
            items.append({"key": tid, "case": row["case"], "arm": "selected", "proposal": p["proposal"],
                          "proposal_sha256": sha})
            have.add(tid)
    out.write_text(json.dumps(items, indent=1))
    print(len(items), "items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
