#!/usr/bin/env python3
"""Final tables for EXPLORE_MEMORY_REPORT.md from the search analysis and the single interleaved replay pass.

Usage: final_tables.py analysis/searches_v1.json final_replays OUT.md OUT.json
Deployment numbers (selected, references, retrieval-only) all come from the final pass: same 2-worker load, same RHS
per case, 1 warm-up + 3 measured, median of the measured runs. "good" uses the thresholds fixed at 18:52.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

CELLS = [("(a) same matrix, new RHS", "m6r1", "exp2a-mem", "exp2a-off", "bank_m6 (m6 r0–r2)"),
         ("(a) same matrix, new RHS", "m8r1", "exp2a-mem", "exp2a-off", "bank_m8 (m8 r1–r2)"),
         ("(b) m8 experience → m6", "m6", "exp2b", "exp1", "bank_m8 (m8 r1–r2)"),
         ("(c) m6 experience → m8", "m8", "exp2c", "exp1", "bank_m6 (m6 r0–r2)")]


def med_replay(d: Path):
    recs = [json.loads(f.read_text()) for f in sorted(d.glob("replay-*.json")) if not f.name.endswith("-0.json")]
    if not recs:
        return None
    acc = [r for r in recs if r.get("accepted")]
    return {"deploy": statistics.median(r["deployment_time_sec"] for r in acc) if len(acc) == len(recs) else None,
            "iterations": statistics.median(r["iteration_count"] for r in recs if r.get("iteration_count") is not None)
            if any(r.get("iteration_count") is not None for r in recs) else None,
            "accepted": f"{len(acc)}/{len(recs)}"}


def f(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"


def main() -> int:
    an = json.loads(Path(sys.argv[1]).read_text())
    fr = Path(sys.argv[2])
    refs = {}
    for case in ("m6", "m8", "m6r1", "m8r1"):
        refs[case] = {n: med_replay(fr / f"{case}__ref_{n}") for n in ("class_default", "gmres200_amg", "student_default")}
    S = {x["task"]: dict(x, final=med_replay(fr / x["task"])) for x in an["searches"]}
    L = ["### References (final pass)", "", "| case | class default (BiCGSTAB+AMG) | GMRES(200)+AMG | student default GMRES(30)+AMG |", "|---|---|---|---|"]
    for c, v in refs.items():
        L.append(f"| {c} | {f(v['class_default']['deploy'])} s ({f(v['class_default']['iterations'],0)} it) | "
                 f"{f(v['gmres200_amg']['deploy'])} s ({f(v['gmres200_amg']['iterations'],0)} it) | "
                 f"{'fails' if v['student_default'] and v['student_default']['deploy'] is None else f(v['student_default']['deploy'])} |")
    rows = {}
    L += ["", "### Per search (deployment = final-pass replay median)", "",
          "| exp | target | rep | memory | selected configuration | deploy (s) | × faster than class default | × GMRES(200)+AMG | trials executed | first try acc / good | trials to good | wall to good (s) | search wall (s) | $ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, x in S.items():
        dC, dR = refs[x["case"]]["class_default"]["deploy"], refs[x["case"]]["gmres200_amg"]["deploy"]
        dep = x["final"]["deploy"] if x["final"] else None
        x["final_deploy"], x["speedup_vs_class_default"] = dep, (dC / dep if dep else None)
        x["ratio_vs_gmres200"] = dep / dR if dep else None
        L.append(f"| {x['exp']} | {x['case']} | {x['rep']} | {', '.join(x['memory']) or 'off'} | {x['selected']} | {f(dep)} | "
                 f"{f(x['speedup_vs_class_default'],2)} | {f(x['ratio_vs_gmres200'],2)} | {x['executions']} | "
                 f"{'yes' if x['first_try_accepted'] else 'no'} / {'yes' if x['first_try_good'] else 'no'} | "
                 f"{x['trials_to_good'] if x['trials_to_good'] else 'not reached'} | {f(x['wall_to_good'],0) if x['wall_to_good'] else 'not reached'} | "
                 f"{f(x['S'],0)} | {x['usd']:.2f} |")
    L += ["", "### Memory on vs memory off (same final setup, same target instances)", "",
          "| cell | target | memory | searches | first try accepted | first try good | reached good | trials to good (each) | median wall to good (s) | median search wall (s) | median deploy (s) | × class default | × GMRES(200)+AMG |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, case, on, off, bank in CELLS:
        for exp, mem in ((on, bank), (off, "off")):
            xs = [x for x in S.values() if x["exp"] == exp and x["case"] == case]
            tg = [x["trials_to_good"] for x in xs]
            wg = [x["wall_to_good"] for x in xs if x["wall_to_good"] is not None]
            dep = [x["final_deploy"] for x in xs if x["final_deploy"]]
            md = statistics.median(dep) if dep else None
            dC, dR = refs[case]["class_default"]["deploy"], refs[case]["gmres200_amg"]["deploy"]
            g = {"cell": label, "target": case, "memory": mem, "n": len(xs),
                 "first_try_accepted": sum(x["first_try_accepted"] for x in xs), "first_try_good": sum(x["first_try_good"] for x in xs),
                 "reached_good": sum(t is not None for t in tg), "trials_to_good": tg,
                 "median_wall_to_good": statistics.median(wg) if len(wg) == len(xs) else None,
                 "wall_to_good_each": [x["wall_to_good"] for x in xs],
                 "median_search_wall": statistics.median(x["S"] for x in xs), "median_deploy": md}
            rows[f"{label}|{case}|{mem}"] = g
            mw = f(g['median_wall_to_good'], 0) if g['median_wall_to_good'] is not None else (
                "not reached in " + str(len(xs) - len(wg)) + "/" + str(len(xs)) if wg else "not reached")
            L.append(f"| {label} | {case} | {mem} | {len(xs)} | {g['first_try_accepted']}/{len(xs)} | {g['first_try_good']}/{len(xs)} | "
                     f"{g['reached_good']}/{len(xs)} | {', '.join(str(t) if t else 'not reached' for t in tg)} | {mw} | "
                     f"{f(g['median_search_wall'],0)} | {f(md)} | {f(dC / md if md else None,2)} | {f(md / dR if md else None,2)} |")
    L += ["", "### Retrieval only (bank incumbent run unchanged on the target, no LLM) vs retrieval + LLM adaptation", "",
          "| target | bank card | retrieved configuration | retrieval-only deploy (s) | memory-on searches: median final deploy (s) |", "|---|---|---|---|---|"]
    retr = {}
    for d in sorted(fr.glob("retr__*")):
        _, target, src = d.name.split("__")
        r = med_replay(d)
        retr[d.name] = r
        on = {"m6r1": "exp2a-mem", "m8r1": "exp2a-mem", "m6": "exp2b", "m8": "exp2c"}[target]
        md = statistics.median(x["final_deploy"] for x in S.values() if x["exp"] == on and x["case"] == target and x["final_deploy"])
        cfg = next((x["selected"] for x in S.values() if x["exp"] == "exp1" and f"{x['case']}-r{x['rep']}" == src), src)
        L.append(f"| {target} | {src} | {cfg} | {f(r['deploy']) if r and r['deploy'] else 'fails (' + (r['accepted'] if r else '?') + ' accepted)'} | {f(md)} |")
    Path(sys.argv[3]).write_text("\n".join(L) + "\n")
    Path(sys.argv[4]).write_text(json.dumps({"refs": refs, "searches": S, "cells": rows, "retrieval_only": retr}, indent=1))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
