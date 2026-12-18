#!/usr/bin/env python3
"""Explore-memory analysis: per-search table (config, deploy, trials, search wall, first try, trials/wall to good).

Usage: analyze_em.py --runs runs/v1 --refs refs [--replays replays] --out-md X.md --out-json X.json
Definitions (fixed before Experiment 1):
  d_C  class default (BiCGSTAB + AMG) replay median deployment on the same case; d_R GMRES(200) + default AMG.
  good          accepted and in-search deployment <= min(2 d_R, d_C / 2)   (last night's Q2 threshold)
  beats default accepted and in-search deployment < d_C
  first try     slot 1 accepted (and slot 1 good)
  trials to good  1-based index of the first good execution
  wall to good  input preparation + provider latency + worker wall of slots 1..k + k/n of the unattributed rest
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path


def cfg_label(action: dict) -> str:
    conf = action.get("configuration") or {}
    s, p = conf.get("solver", {}), conf.get("preconditioner", {})
    name = {"gmres": "GMRES", "fgmres": "FGMRES", "bicgstab": "BiCGSTAB", "pcg": "PCG"}.get(s.get("method"), s.get("method"))
    if s.get("krylov_dim") is not None:
        name += f"({s['krylov_dim']})"
    fam = p.get("family")
    if fam == "amg":
        a = p["amg"]
        extra = f"AMG[{a['coarsen_type']},{a['relax_down']}/{a['relax_up']},{a['relax_coarse']},θ={a['strong_threshold']:g},sw={a['num_sweeps']}]"
    elif fam == "ilu":
        a = p["ilu"]
        extra = f"ILU[{a['type']},k={a['fill_level']},drop={a['drop_threshold']:g},nnz={a['max_nnz_row']}]"
    else:
        extra = "none"
    return f"{name}+{extra} it≤{s.get('max_iter')}"


def ref_medians(refs: Path) -> dict:
    out = {}
    for d in sorted(refs.glob("*__ref_*")):
        case, name = d.name.split("__", 1)
        recs = [json.loads(f.read_text()) for f in sorted(d.glob("replay-*.json")) if not f.name.endswith("-0.json")]
        acc = [r for r in recs if r.get("accepted")]
        out.setdefault(case, {})[name] = {
            "deploy": statistics.median(r["deployment_time_sec"] for r in acc) if acc and len(acc) == len(recs) else None,
            "solve": statistics.median(r["solve_time_sec"] for r in acc) if acc and len(acc) == len(recs) else None,
            "iterations": acc[0].get("iteration_count") if acc else recs[0].get("iteration_count") if recs else None,
            "measured": len(recs), "accepted": len(acc)}
    return out


def replay_median(replays: Path | None, key: str) -> dict | None:
    if replays is None:
        return None
    d = replays / key
    recs = [json.loads(f.read_text()) for f in sorted(d.glob("replay-*.json")) if not f.name.endswith("-0.json")]
    if not recs:
        return None
    acc = [r for r in recs if r.get("accepted")]
    return {"deploy": statistics.median(r["deployment_time_sec"] for r in acc) if len(acc) == len(recs) else None,
            "measured": len(recs), "accepted": len(acc)}


def load(path: Path, refs: dict, replays: Path | None) -> dict:
    row = json.loads(path.read_text())
    res = row["search"]["result"]
    run = res["run"]
    props = sorted(run["proposals"], key=lambda p: p["proposal_index"])
    pp = {p["proposal_index"]: p for p in res["private_proposals"]}
    case = row["case"]
    dC = refs[case]["ref_class_default"]["deploy"]
    dR = refs[case]["ref_gmres200_amg"]["deploy"]
    good_thr = min(2 * dR, dC / 2)
    lat = {p["proposal_index"]: p.get("provider_latency_sec") or 0.0 for p in props}
    usd = sum(p.get("provider_cost_usd") or 0.0 for p in props)
    execs = []
    for e in sorted(run["executions"], key=lambda e: e["execution_index"]):
        p = pp[e["source_proposal_index"]]
        dep = None
        if e.get("accepted") and all(e.get(k) is not None for k in ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")):
            dep = e["preprocess_time_sec"] + e["setup_time_sec"] + e["solve_time_sec"]
        execs.append({"slot": e["source_proposal_index"], "sha": e["action_sha256"], "accepted": bool(e.get("accepted")),
                      "deploy": dep, "solve": e.get("solve_time_sec"), "iterations": e.get("iteration_count"),
                      "failure": e.get("failure_label") or e.get("failure_category"), "wall": e.get("action_worker_wall_time_sec") or 0.0,
                      "config": cfg_label(p["proposal"]["action"]), "good": dep is not None and dep <= good_thr,
                      "beats_default": dep is not None and dep < dC})
    n = len(props)
    S, prep = row["search_wall_time_sec"], row["input_preparation_time_sec"]
    rest = S - prep - sum(lat.values()) - sum(e["wall"] for e in execs)

    def wall_upto(k: int) -> float:  # first k slots (0..k-1)
        return prep + sum(lat[i] for i in range(k)) + sum(e["wall"] for e in execs if e["slot"] < k) + (k / n) * rest

    sel = next((e for e in execs if e["sha"] == row.get("selected_action_sha256")), None)
    first_good = next((e for e in execs if e["good"]), None)
    first_beat = next((e for e in execs if e["beats_default"]), None)
    slot1 = next((e for e in execs if e["slot"] == 0), None)
    tid = path.parent.name
    rp = replay_median(replays, tid) if sel else None
    return {"task": tid, "exp": row["exp"], "case": case, "rep": row["repetition"],
            "memory": [f"{m['case']} r{m['rep']}" for m in row.get("memory_provenance") or []],
            "status": row["status"], "proposals": n, "executions": len(execs), "S": S, "usd": usd,
            "d_C": dC, "d_R": dR, "good_threshold": good_thr,
            "selected": sel["config"] if sel else None, "selected_slot": sel["slot"] + 1 if sel else None,
            "selected_in_search_deploy": sel["deploy"] if sel else None,
            "selected_replay_deploy": rp["deploy"] if rp else None,
            "selected_good": bool(sel and sel["good"]), "selected_beats_default": bool(sel and sel["beats_default"]),
            "first_try_accepted": bool(slot1 and slot1["accepted"]), "first_try_good": bool(slot1 and slot1["good"]),
            "trials_to_good": first_good["slot"] + 1 if first_good else None,
            "wall_to_good": wall_upto(first_good["slot"] + 1) if first_good else None,
            "trials_to_beat_default": first_beat["slot"] + 1 if first_beat else None,
            "wall_to_beat_default": wall_upto(first_beat["slot"] + 1) if first_beat else None,
            "trajectory": execs,
            "non_executed": [{"slot": p["proposal_index"] + 1, "parse": p.get("parse_status"), "legality": p.get("legality_status"),
                              "duplicate": p.get("duplicate"), "terminal": p.get("terminal_outcome")}
                             for p in props if p["proposal_index"] not in {e["slot"] for e in execs}]}


def fmt(x, nd=1):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--replays", type=Path)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args()
    refs = ref_medians(a.refs)
    rows = []
    for r in a.runs:
        for f in sorted(glob.glob(str(r / "**" / "search.json"), recursive=True)):
            rows.append(load(Path(f), refs, a.replays))
    L = ["| exp | case | rep | memory | selected configuration (slot) | deploy in search / replay (s) | trials | S (s) | first try acc / good | trials to good | wall to good (s) | $ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['exp']} | {x['case']} | {x['rep']} | {', '.join(x['memory']) or 'off'} | {x['selected'] or 'none'} ({fmt(x['selected_slot'])}) | "
                 f"{fmt(x['selected_in_search_deploy'])} / {fmt(x['selected_replay_deploy'])} | {x['executions']} | {fmt(x['S'], 0)} | "
                 f"{'yes' if x['first_try_accepted'] else 'no'} / {'yes' if x['first_try_good'] else 'no'} | {fmt(x['trials_to_good'])} | {fmt(x['wall_to_good'], 0)} | {x['usd']:.2f} |")
    groups = {}
    for x in rows:
        groups.setdefault((x["exp"], x["case"]), []).append(x)
    L += ["", "| exp | target | searches | first try accepted | first try good | reached good | trials to good (each) | wall to good s (each) | beats class default | selected deploy s (median) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    agg = {}
    for (exp, case), xs in sorted(groups.items()):
        n = len(xs)
        tg = [x["trials_to_good"] for x in xs]
        wg = [x["wall_to_good"] for x in xs]
        dep = [x["selected_replay_deploy"] or x["selected_in_search_deploy"] for x in xs if x["selected"]]
        agg[f"{exp}:{case}"] = {"n": n, "first_try_accepted": sum(x["first_try_accepted"] for x in xs),
                                "first_try_good": sum(x["first_try_good"] for x in xs),
                                "reached_good": sum(t is not None for t in tg), "trials_to_good": tg, "wall_to_good": wg,
                                "beats_default": sum(x["selected_beats_default"] for x in xs),
                                "selected_deploy_median": statistics.median(dep) if dep else None}
        g = agg[f"{exp}:{case}"]
        L.append(f"| {exp} | {case} | {n} | {g['first_try_accepted']}/{n} | {g['first_try_good']}/{n} | {g['reached_good']}/{n} | "
                 f"{', '.join(fmt(t) for t in tg)} | {', '.join(fmt(w, 0) for w in wg)} | {g['beats_default']}/{n} | {fmt(g['selected_deploy_median'])} |")
    L += ["", "References (replay median deployment, s): " + "; ".join(
        f"{c}: class default {fmt(v['ref_class_default']['deploy'])}, GMRES(200)+AMG {fmt(v['ref_gmres200_amg']['deploy'])}, "
        f"student default {fmt(v['ref_student_default']['deploy'])}" for c, v in sorted(refs.items()))]
    a.out_md.write_text("\n".join(L) + "\n")
    a.out_json.write_text(json.dumps({"refs": refs, "searches": rows, "groups": agg}, indent=1))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
