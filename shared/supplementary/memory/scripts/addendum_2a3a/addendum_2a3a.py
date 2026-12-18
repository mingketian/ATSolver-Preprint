#!/usr/bin/env python3
"""Read-only 2A/3A audit (addendum): explicit run manifest, rebuilt table, paired savings with matrix IDs, preset
status on unsolved workloads. No code or record is changed; the student's summary.json is only read for a cross-check.

Usage: addendum_2a3a.py M_PRESETS_DIR OUT_DIR
  M_PRESETS_DIR = working copy experiments/a_items/m_presets (formal/, formal_quarantine/, frozen.json)
Definitions (the student's, rebuttal_analysis.py): accepted = search.result.satisfied (>= 1 accepted execution);
deployment = median over the 5 measured replays (replay-1..5) of preprocess+setup+solve, status "stable" only if the
warm-up and all 5 measured replays are accepted; paired ratio = ATSolver / control on jointly stable workloads,
geometric mean over matrices; reduction = 1 - ratio.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ["restricted_atsolver", "model_based", "smac", "random"]
PER_ACTION, DEADLINE = 30.0, 60.0


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "formal/manifest.json").read_text())
    wls = {w["workload_id"]: w for w in manifest["workloads"]}
    legal = {wid: a["legal_preset_hashes"] for wid, a in manifest["input_audits"].items()}
    hash_to_preset = {wid: {h: n for n, h in d.items()} for wid, d in legal.items()}
    tasks, run_manifest = {}, []
    for d in sorted((root / "formal/tasks").iterdir()):
        row = json.loads((d / "search.json").read_text())
        key = (row["workload_id"], row["arm"])
        res = row["search"]["result"]
        execs = sorted(res["run"]["executions"], key=lambda e: e["execution_index"])
        reps = []
        for i in range(6):
            f = d / f"replay-{i}.json"
            if f.exists():
                r = json.loads(f.read_text())
                dep = (r["preprocess_time_sec"] + r["setup_time_sec"] + r["solve_time_sec"]) if r.get("accepted") and all(
                    r.get(k) is not None for k in ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")) else None
                reps.append({"file": f"{d.name}/replay-{i}.json", "sha256": sha(f), "index": i, "warmup": i == 0,
                             "accepted": bool(r.get("accepted")), "deployment_sec": dep,
                             "selected_action_sha256": r.get("selected_action_sha256")})
        satisfied = bool(res["satisfied"]) if row["status"] == "completed" else None
        measured = [r for r in reps if not r["warmup"]]
        stable = (satisfied and len(reps) == 6 and all(r["accepted"] for r in reps)
                  and all(r["selected_action_sha256"] == row["selected_action_sha256"] for r in reps))
        dep_med = statistics.median(r["deployment_sec"] for r in measured) if stable else None
        wid = row["workload_id"]
        t = {"task_dir": d.name, "workload_id": wid, "matrix": wid.split("::")[0], "K": int(wid.split("::rhs")[1]),
             "arm": row["arm"], "search_file_sha256": sha(d / "search.json"), "status": row["status"],
             "accepted": satisfied, "acceptance_source": "search.json: search.result.satisfied",
             "selected_preset": hash_to_preset[wid].get(row["selected_action_sha256"]) if row["selected_action_sha256"] else None,
             "replay_files": reps, "replay_stable": bool(stable), "deployment_median_sec": dep_med,
             "deployment_source": "replay-1..5 (replay-0 = warm-up, excluded)" if stable else None,
             "executions": [{"slot": e["source_proposal_index"] + 1, "preset": hash_to_preset[wid].get(e["action_sha256"]),
                             "accepted": bool(e.get("accepted")), "failure_label": e.get("failure_label"),
                             "wall": e.get("action_worker_wall_time_sec") or 0.0, "timed_out": bool(e.get("action_worker_timed_out")),
                             "iterations": e.get("iteration_count"), "residual": e.get("true_relative_residual")} for e in execs]}
        tasks[key] = t
        run_manifest.append({k: t[k] for k in ("task_dir", "workload_id", "K", "arm", "search_file_sha256", "status",
                                                "accepted", "selected_preset", "replay_stable", "deployment_median_sec")}
                            | {"replay_files": [(r["file"], r["sha256"][:16]) for r in reps]})
    assert len(tasks) == 420, len(tasks)
    quarantine = []
    for d in sorted((root / "formal_quarantine").iterdir()):
        files = sorted(p.name for p in d.iterdir())
        rec = {"dir": d.name, "files": files}
        if (d / "search.json").exists():
            q = json.loads((d / "search.json").read_text())
            rec.update(kind="search", workload_id=q["workload_id"], arm=q["arm"], status=q["status"],
                       used_in_table=False, replacement=f"formal/tasks/{d.name.split('.')[0]}/search.json (fresh rerun)",
                       replacement_status=tasks[(q["workload_id"], q["arm"])]["status"])
        else:
            q = json.loads((d / "replay-5.json").read_text())
            base_dir = d.name.split(".")[0]
            k = next(k for k, t in tasks.items() if t["task_dir"] == base_dir)
            rec.update(kind="replay", workload_id=k[0], arm=k[1], quarantined_accepted=q.get("accepted"),
                       infrastructure_error=q.get("infrastructure_error"), used_in_table=False,
                       replacement=f"formal/tasks/{base_dir}/replay-5.json (fresh rerun)",
                       replacement_accepted=next(r["accepted"] for r in tasks[k]["replay_files"] if r["index"] == 5))
        quarantine.append(rec)
    # cross-check with the student's summary.json
    summ = json.loads((root / "formal/summary.json").read_text())
    mism = []
    for r in summ["records"]:
        t = tasks[(r["workload_id"], r["arm"])]
        s_acc = r["search"]["accepted"]
        s_dep = (r["replay"].get("medians") or {}).get("deployment_time_sec") if r["replay"]["status"] == "stable" else None
        if s_acc != t["accepted"] or (s_dep is None) != (t["deployment_median_sec"] is None) or (
                s_dep is not None and not math.isclose(s_dep, t["deployment_median_sec"], rel_tol=1e-12)):
            mism.append(r["workload_id"] + "/" + r["arm"])
    # table + paired savings
    table, paired = {}, {}
    for K in (2, 8, 32):
        ids = sorted(w for w in wls if int(w.split("::rhs")[1]) == K)
        table[K] = {arm: {"accepted": sum(bool(tasks[(w, arm)]["accepted"]) for w in ids),
                          "replay_stable": sum(tasks[(w, arm)]["replay_stable"] for w in ids)} for arm in ARMS}
        for b in ARMS[1:]:
            rows = []
            both = sum(bool(tasks[(w, "restricted_atsolver")]["accepted"]) and bool(tasks[(w, b)]["accepted"]) for w in ids)
            for w in ids:
                A, B = tasks[(w, "restricted_atsolver")], tasks[(w, b)]
                if A["replay_stable"] and B["replay_stable"]:
                    rows.append({"matrix": A["matrix"], "atsolver_preset": A["selected_preset"], "control_preset": B["selected_preset"],
                                 "atsolver_sec": A["deployment_median_sec"], "control_sec": B["deployment_median_sec"],
                                 "ratio": A["deployment_median_sec"] / B["deployment_median_sec"]})
            g = math.exp(statistics.mean(math.log(r["ratio"]) for r in rows)) if rows else None
            same = sum(r["atsolver_preset"] == r["control_preset"] for r in rows)
            paired[f"{K}:{b}"] = {"both_accepted": both, "joint_stable": len(rows), "same_preset_pairs": same,
                                  "different_preset_pairs": len(rows) - same, "ratio": g,
                                  "reduction_pct": None if g is None else 100 * (1 - g),
                                  "student_summary_ratio": summ["by_rhs_count"][str(K)]["contrasts"][f"restricted_atsolver_vs_{b}"]
                                  ["replay_timing"]["deployment_time_sec"].get("geometric_mean_matrix_median_ratio"), "pairs": rows}
    # unsolved workloads: preset status
    unsolved = {}
    for w in sorted(wls):
        if any(tasks[(w, arm)]["accepted"] for arm in ARMS):
            continue
        status = {}
        for name, h in sorted(legal[w].items()):
            tries = []
            for arm in ARMS:
                used = 0.0
                for e in tasks[(w, arm)]["executions"]:
                    eff = min(PER_ACTION, max(0.0, DEADLINE - used))
                    if e["preset"] == name:
                        # a deadline-cut run never had its full per-action budget, whatever its timed_out flag says
                        full = e["failure_label"] != "workload_deadline_exceeded" and (
                            eff >= PER_ACTION - 1e-9 or not e["timed_out"])
                        tries.append({"arm": arm, "slot": e["slot"], "failure": e["failure_label"], "wall": round(e["wall"], 2),
                                      "effective_action_budget_sec": round(eff, 2), "full_budget": full,
                                      "residual": e["residual"], "iterations": e["iterations"]})
                    used += e["wall"]
            status[name] = ("untried" if not tries else "failed under full budget" if any(t["full_budget"] for t in tries)
                            else "failed only under a truncated budget")
            status[name] = {"status": status[name], "tries": tries}
        unsolved[w] = status
    doc = {"run_manifest": run_manifest, "quarantine": quarantine, "summary_mismatches": mism, "table": table,
           "paired": paired, "unsolved": unsolved}
    (out / "addendum_2a3a.json").write_text(json.dumps(doc, indent=1))
    (out / "run_manifest_2a3a.json").write_text(json.dumps(run_manifest, indent=1))
    L = [f"tasks {len(tasks)}; summary.json mismatches: {len(mism)} {mism[:5]}", "quarantine:"]
    L += [f"  {q}" for q in quarantine]
    for K in (2, 8, 32):
        L.append(f"K={K} " + "; ".join(f"{a}: acc {v['accepted']}/35 stable {v['replay_stable']}" for a, v in table[K].items()))
        for b in ARMS[1:]:
            p = paired[f"{K}:{b}"]
            L.append(f"   vs {b}: both acc {p['both_accepted']}, joint stable {p['joint_stable']} (same preset {p['same_preset_pairs']}), "
                     f"reduction {p['reduction_pct']:.2f}% (student ratio {p['student_summary_ratio']:.6f} vs {p['ratio']:.6f})")
    L.append(f"unsolved workloads: {len(unsolved)}")
    for w, st in unsolved.items():
        L.append(f"  {w}: " + "; ".join(f"{n}={v['status']}" for n, v in st.items()))
    (out / "addendum_2a3a_console.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
