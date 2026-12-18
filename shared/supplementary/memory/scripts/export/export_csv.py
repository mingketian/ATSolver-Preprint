#!/usr/bin/env python3
"""Export the explore-memory and 2A/3A result tables as CSV (read-only on the JSON results; writes new CSV files).

Usage: python export_csv.py STUDY_DIR
  STUDY_DIR = run_ATSolver/study/explore-feasibility-2026-11-14
Writes explore-memory/results/csv/*.csv and a-items/addendum/csv/*.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

S = Path(sys.argv[1]).resolve()
ft = json.loads((S / "explore-memory/results/final_tables.json").read_text())
add = json.loads((S / "a-items/addendum/addendum_2a3a.json").read_text())
addd = json.loads((S / "a-items/addendum/addendum_d.json").read_text())


def write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(path, len(rows), "rows")


E = S / "explore-memory/results/csv"
refs = ft["refs"]
write(E / "references.csv", ["instance", "arm", "deploy_sec", "iterations", "accepted"],
      [[c, a, v["deploy"], v["iterations"], v["accepted"]] for c, d in refs.items() for a, v in d.items()])
write(E / "per_search.csv",
      ["task", "exp", "target", "rep", "memory_cards", "selected_configuration", "final_deploy_sec", "speedup_vs_class_default",
       "ratio_vs_gmres200_amg", "proposals", "executions", "first_trial_accepted", "first_trial_good", "trials_to_good",
       "wall_to_good_sec", "search_wall_sec", "good_threshold_sec", "selected_in_search_deploy_sec", "usd"],
      [[k, s["exp"], s["case"], s["rep"], ";".join(s["memory"]), s["selected"], s["final_deploy"], s["speedup_vs_class_default"],
        s["ratio_vs_gmres200"], s["proposals"], s["executions"], s["first_try_accepted"], s["first_try_good"],
        s["trials_to_good"], s["wall_to_good"], s["S"], s["good_threshold"], s["selected_in_search_deploy"], s["usd"]]
       for k, s in ft["searches"].items()])
write(E / "trajectories.csv",
      ["task", "slot", "configuration", "accepted", "in_search_deploy_sec", "solve_sec", "iterations", "failure", "elapsed_wall_sec"],
      [[k, t["slot"], t["config"], t["accepted"], t["deploy"], t["solve"], t["iterations"], t["failure"], t["wall"]]
       for k, s in ft["searches"].items() for t in s["trajectory"]])
write(E / "memory_on_vs_off.csv",
      ["cell", "target", "memory", "searches", "first_trial_accepted", "first_trial_good", "reached_good", "trials_to_good_each",
       "wall_to_good_each_sec", "median_wall_to_good_sec", "median_search_wall_sec", "median_deploy_sec",
       "speedup_vs_class_default", "ratio_vs_gmres200_amg"],
      [[c["cell"], c["target"], c["memory"], c["n"], c["first_try_accepted"], c["first_try_good"], c["reached_good"],
        ";".join("" if x is None else str(x) for x in c["trials_to_good"]),
        ";".join("" if x is None else f"{x:.3f}" for x in c["wall_to_good_each"]), c["median_wall_to_good"],
        c["median_search_wall"], c["median_deploy"], refs[c["target"]]["class_default"]["deploy"] / c["median_deploy"],
        c["median_deploy"] / refs[c["target"]]["gmres200_amg"]["deploy"]] for c in ft["cells"].values()])
write(E / "retrieval_only.csv", ["target", "bank_card", "retrieved_configuration", "deploy_sec", "iterations", "accepted"],
      [[k.split("__")[1], k.split("__")[2],
        ft["searches"][f"v1-exp1-{k.split('__')[2]}"]["selected"], v["deploy"], v["iterations"], v["accepted"]]
       for k, v in ft["retrieval_only"].items()])

A = S / "a-items/addendum/csv"
write(A / "run_manifest_2a3a.csv",
      ["task_dir", "workload_id", "K", "arm", "status", "accepted", "selected_preset", "replay_stable", "deployment_median_sec",
       "search_file_sha256"],
      [[r["task_dir"], r["workload_id"], r["K"], r["arm"], r["status"], r["accepted"], r["selected_preset"], r["replay_stable"],
        r["deployment_median_sec"], r["search_file_sha256"]] for r in add["run_manifest"]])
write(A / "paired_savings_2a3a.csv",
      ["K", "control", "matrix", "atsolver_preset", "control_preset", "atsolver_sec", "control_sec", "ratio"],
      [[k.split(":")[0], k.split(":")[1], p["matrix"], p["atsolver_preset"], p["control_preset"], p["atsolver_sec"],
        p["control_sec"], p["ratio"]] for k, v in add["paired"].items() for p in v["pairs"]])
write(A / "paired_savings_summary_2a3a.csv",
      ["K", "control", "both_accepted", "joint_stable", "same_preset_pairs", "different_preset_pairs", "ratio", "reduction_pct"],
      [[k.split(":")[0], k.split(":")[1], v["both_accepted"], v["joint_stable"], v["same_preset_pairs"],
        v["different_preset_pairs"], v["ratio"], v["reduction_pct"]] for k, v in add["paired"].items()])
write(A / "unsolved_presets_2a3a.csv", ["workload_id", "preset", "status", "tries"],
      [[w, p, v["status"], len(v["tries"])] for w, ps in add["unsolved"].items() for p, v in ps.items()])
write(A / "interleaved_replay_d.csv",
      ["K", "control", "joint_interleaved", "joint_original", "reduction_pct_interleaved", "ci95_low_pct", "ci95_high_pct",
       "reduction_pct_original", "same_preset_pairs"],
      [[k.split(":")[0], k.split(":")[1], v["joint"], v["original_joint"], v["reduction_pct"], v["ci_reduction_pct"][0],
        v["ci_reduction_pct"][1], v["original_reduction_pct"], v["same_preset"]] for k, v in addd["contrasts"].items()])
