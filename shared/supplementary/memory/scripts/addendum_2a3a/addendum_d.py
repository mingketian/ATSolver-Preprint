#!/usr/bin/env python3
"""2A/3A addendum (d): paired deployment savings recomputed from the interleaved one-load replay pass.

Usage: addendum_d.py ADDENDUM_JSON REPLAY_DIR OUT.md OUT.json
For every arm selection the deployment is the median of replay-1..5 of its (workload, preset) item, shared by every
arm that selected the same preset on that workload (so same-preset pairs have ratio exactly 1). Stable = warm-up and all
5 measured replays accepted. Contrasts use the same jointly-stable rule and geometric mean as the student's analysis.
Also reported: the original numbers and a paired-matrix percentile bootstrap (2000 samples, fixed seed).
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

ARMS = ["restricted_atsolver", "model_based", "smac", "random"]


def gm(xs):
    return math.exp(statistics.mean(math.log(x) for x in xs)) if xs else None


def main() -> int:
    add = json.loads(Path(sys.argv[1]).read_text())
    rd = Path(sys.argv[2])
    rep = {}
    for d in sorted(p for p in rd.iterdir() if p.is_dir()):
        recs = {int(f.stem.split("-")[1]): json.loads(f.read_text()) for f in d.glob("replay-*.json")}
        if len(recs) != 6:
            raise SystemExit(f"incomplete replay set {d.name}: {sorted(recs)}")
        stable = all(r["accepted"] for r in recs.values())
        rep[recs[0]["key"]] = statistics.median(recs[i]["deployment_time_sec"] for i in range(1, 6)) if stable else None
    sel = {(r["workload_id"], r["arm"]): r for r in add["run_manifest"]}
    L = ["| K | ATSolver vs | jointly stable (interleaved / original) | reduction, interleaved [95% CI] | reduction, original | same-preset pairs |",
         "|---|---|---|---|---|---|"]
    out = {}
    for K in (2, 8, 32):
        ids = sorted({w for w, _ in sel if w.endswith(f"::rhs{K}")})
        for b in ARMS[1:]:
            pairs = []
            for w in ids:
                A, B = sel[(w, "restricted_atsolver")], sel[(w, b)]
                if not (A["accepted"] and B["accepted"]):
                    continue
                a = rep.get(f"{w}|{A['selected_preset']}")
                c = rep.get(f"{w}|{B['selected_preset']}")
                if a and c:
                    pairs.append((w, a / c, A["selected_preset"] == B["selected_preset"]))
            g = gm([p[1] for p in pairs])
            rng = random.Random(20261114 + K)
            boots = sorted(gm([pairs[rng.randrange(len(pairs))][1] for _ in pairs]) for _ in range(2000))
            lo, hi = boots[50], boots[1949]
            orig = add["paired"][f"{K}:{b}"]
            out[f"{K}:{b}"] = {"joint": len(pairs), "ratio": g, "reduction_pct": 100 * (1 - g),
                               "ci_reduction_pct": [100 * (1 - hi), 100 * (1 - lo)], "original_reduction_pct": orig["reduction_pct"],
                               "original_joint": orig["joint_stable"], "same_preset": sum(p[2] for p in pairs),
                               "pairs": [{"workload_id": w, "ratio": r, "same_preset": s} for w, r, s in pairs]}
            o = out[f"{K}:{b}"]
            L.append(f"| {K} | {b} | {o['joint']} / {o['original_joint']} | {o['reduction_pct']:.1f}% [{o['ci_reduction_pct'][0]:.1f}, {o['ci_reduction_pct'][1]:.1f}] | "
                     f"{o['original_reduction_pct']:.1f}% | {o['same_preset']} |")
    unstable = sorted(k for k, v in rep.items() if v is None)
    L += ["", f"Distinct (workload, preset) items replayed: {len(rep)}; not stable in this pass: {len(unstable)} {unstable}"]
    Path(sys.argv[3]).write_text("\n".join(L) + "\n")
    Path(sys.argv[4]).write_text(json.dumps({"contrasts": out, "unstable_items": unstable, "item_medians": rep}, indent=1))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
