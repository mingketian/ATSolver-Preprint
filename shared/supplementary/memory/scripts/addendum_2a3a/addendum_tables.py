#!/usr/bin/env python3
"""Markdown tables from addendum/addendum_2a3a.json: paired savings with matrix IDs; preset status on unsolved workloads."""
import json
d = json.load(open('addendum/addendum_2a3a.json'))
L = ["# 2A/3A addendum: paired deployment savings with matrix IDs (ATSolver / control, jointly stable replays)", ""]
for key, p in d['paired'].items():
    K, b = key.split(':')
    L += [f"## K = {K}, restricted ATSolver vs {b}: both accepted {p['both_accepted']}, joint stable {p['joint_stable']} "
          f"(same preset {p['same_preset_pairs']}, different {p['different_preset_pairs']}); geometric-mean ratio {p['ratio']:.4f} → reduction {p['reduction_pct']:.2f}%",
          "", "| matrix | ATSolver preset | control preset | ATSolver s | control s | ratio |", "|---|---|---|---|---|---|"]
    L += [f"| {r['matrix']} | {r['atsolver_preset']} | {r['control_preset']} | {r['atsolver_sec']:.4g} | {r['control_sec']:.4g} | {r['ratio']:.3f} |"
          for r in sorted(p['pairs'], key=lambda r: r['ratio'])]
    L.append("")
open('addendum/paired_savings_2a3a.md', 'w').write("\n".join(L) + "\n")
U = ["# 2A/3A addendum: legal presets on the workloads no arm solved", "",
     "Status per legal preset over all four arms' executions. *Full budget* = the execution ended on its own failure (max_iter reached, memory, setup, singular factor) or timed out with the full 30 s per-action budget; *truncated* = cut by the 60 s cumulative budget (`workload_deadline_exceeded`, or a timeout with less than 30 s left; reconstructed from recorded worker wall times).", "",
     "| workload | preset | status | tries (arm slot: failure, wall s, budget s) |", "|---|---|---|---|"]
for w, st in d['unsolved'].items():
    for n, v in st.items():
        tr = "; ".join(f"{t['arm']} {t['slot']}: {t['failure']}, {t['wall']}, {t['effective_action_budget_sec']}" for t in v['tries']) or "—"
        U.append(f"| {w} | {n} | {v['status']} | {tr} |")
open('addendum/unsolved_presets_2a3a.md', 'w').write("\n".join(U) + "\n")
print("ok")
