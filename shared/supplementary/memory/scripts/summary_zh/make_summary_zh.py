#!/usr/bin/env python3
"""Build the Chinese summary (LaTeX) of the explore-memory study and the 2A/3A addendum.

Every number in the document is read here from a result file in the study folder; nothing is typed by hand.
Usage: python make_summary_zh.py STUDY_DIR OUT.tex
  STUDY_DIR = run_ATSolver/study/explore-feasibility-2026-11-14
Sources:
  explore-memory/results/final_tables.json      Exp 1 / Exp 2 / retrieval-only / references (final replay pass)
  explore-memory/results/wall_breakdown.md      search-wall breakdown
  explore-memory/verification/verification_1abc.json   read-only checks 1a-1c
  explore-memory/m1/instrumented_gmres150_m8.json      raw output of m1_instrumented.py
  explore-memory/inputs/rhs_check.json, inputs_manifest.json
  explore-memory/plans/v1.frozen.json, driver/provider_sonnet55.json
  explore-memory/PROGRESS.md (bank build times), PLAN.md (overall API tally)
  a-items/addendum/addendum_2a3a.json, addendum_d.json
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

S = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
EM = S / "explore-memory"


def J(p):
    return json.loads((S / p).read_text())


ft = J("explore-memory/results/final_tables.json")
ver = J("explore-memory/verification/verification_1abc.json")
m1_raw = (EM / "m1/instrumented_gmres150_m8.json").read_text()
m1 = json.loads(m1_raw)
rhs = J("explore-memory/inputs/rhs_check.json")
inputs = J("explore-memory/inputs/inputs_manifest.json")
plan = J("explore-memory/plans/v1.frozen.json")
prov = J("explore-memory/driver/provider_sonnet55.json")
add = J("a-items/addendum/addendum_2a3a.json")
addd = J("a-items/addendum/addendum_d.json")
progress = (EM / "PROGRESS.md").read_text()
plan_md = (S / "PLAN.md").read_text()

refs, srch, cells, retr = ft["refs"], ft["searches"], ft["cells"], ft["retrieval_only"]


# ------------------------------------------------------------------------------------------------ formatting
def esc(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def cfg(s: str) -> str:
    s = esc(s)
    for a, b in (("θ", r"$\theta$"), ("≤", r"$\le$"), ("ℓ", r"$\ell$"), ("→", r"$\to$"), ("×", r"$\times$"),
                 ("–", "--")):
        s = s.replace(a, b)
    return s


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def r0(x):
    return f"{x:.0f}"


def yn(b):
    return "是" if b else "否"


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


V = {}  # placeholder values


def put(k, v):
    V[k] = v


CD = {c: refs[c]["class_default"]["deploy"] for c in refs}
G2 = {c: refs[c]["gmres200_amg"]["deploy"] for c in refs}
CDI = {c: refs[c]["class_default"]["iterations"] for c in refs}
G2I = {c: refs[c]["gmres200_amg"]["iterations"] for c in refs}

# ------------------------------------------------------------------------------------------------ Exp 1
e1 = {c: [srch[f"v1-exp1-{c}-r{r}"] for r in range(3)] for c in ("m6", "m8")}
beat = [s for c in e1 for s in e1[c] if s["final_deploy"] < CD[s["case"]]]
put("e1_beat", str(len(beat)))
m6d = [s["final_deploy"] for s in e1["m6"]]
put("m6_min", f1(min(m6d))); put("m6_max", f1(max(m6d))); put("m6_cd", f1(CD["m6"])); put("m6_r", f1(G2["m6"]))
m6sp = [CD["m6"] / d for d in m6d]
put("m6_sp_min", f1(min(m6sp))); put("m6_sp_max", f1(max(m6sp)))
m8good = sorted(s["final_deploy"] for s in e1["m8"] if s["final_deploy"] < CD["m8"])
m8bad = [s for s in e1["m8"] if s["final_deploy"] >= CD["m8"]]
put("m8a", f1(m8good[0])); put("m8b", f1(m8good[1])); put("m8_cd", f1(CD["m8"])); put("m8_r", f1(G2["m8"]))
put("m8_beat", str(len(m8good)))
put("m8_bad", f1(m8bad[0]["final_deploy"]) if m8bad else "--")
put("m8_bad_cfg", cfg(m8bad[0]["selected"]) if m8bad else "--")
m6ratio = [d / G2["m6"] for d in m6d]
m8ratio = [d / G2["m8"] for d in m8good]
put("m6_rr", f"{min(m6ratio):.1f}--{max(m6ratio):.1f}"); put("m8_rr", f"{min(m8ratio):.1f}--{max(m8ratio):.1f}")
restarts = set()
for s in e1["m8"]:
    for t in s["trajectory"]:
        m = re.match(r"F?GMRES\((\d+)\)", t["config"] or "")
        if m and int(m.group(1)) > 100:
            restarts.add(int(m.group(1)))
put("m8_restarts", "、".join(str(x) for x in sorted(restarts)))
put("sd_iters", str(refs["m6"]["student_default"]["iterations"]))

rows = []
for c in ("m6", "m8"):
    d = [s["final_deploy"] for s in e1[c]]
    rows.append(" & ".join([c, f"{f1(CD[c])} ({CDI[c]})", f"{f1(G2[c])} ({G2I[c]})",
                            " / ".join(f1(x) for x in d), " / ".join(f2(CD[c] / x) for x in d),
                            " / ".join(f2(x / G2[c]) for x in d)]) + r" \\")
put("tab_exp1", "\n".join(rows))

# ------------------------------------------------------------------------------------------------ Exp 2 cells
CELLNAME = {"(a) same matrix, new RHS": "(a) 同矩阵、新 RHS", "(b) m8 experience → m6": r"(b) m8 经验 $\to$ m6",
            "(c) m6 experience → m8": r"(c) m6 经验 $\to$ m8"}


def memname(m):
    return "关" if m == "off" else cfg(m)


def ttg(lst):
    return ", ".join("未达到" if x is None else str(x) for x in lst)


def wtg(c):
    each = c["wall_to_good_each"]
    nr = sum(x is None for x in each)
    if nr == 0:
        return r0(c["median_wall_to_good"])
    if nr == len(each):
        return "均未达到"
    rest = "、".join(r0(x) for x in each if x is not None)
    return f"{nr}/{len(each)} 未达到（其余 {rest}）"


rows = []
order = list(cells.keys())
for k in order:
    c = cells[k]
    t = c["target"]
    md = c["median_deploy"]
    rows.append(" & ".join([CELLNAME[c["cell"]], t, memname(c["memory"]), f"{c['first_try_accepted']}/{c['n']}",
                            f"{c['first_try_good']}/{c['n']}", f"{c['reached_good']}/{c['n']}", ttg(c["trials_to_good"]),
                            wtg(c), r0(c["median_search_wall"]), f1(md), f2(CD[t] / md), f2(md / G2[t])]) + r" \\")
    if c["memory"] == "off" and k != order[-1]:
        rows.append(r"\midrule")
put("tab_exp2", "\n".join(rows))

# compact on/off table for the conclusions
pairs = []
for i in range(0, len(order), 2):
    on, off = cells[order[i]], cells[order[i + 1]]
    assert on["memory"] != "off" and off["memory"] == "off" and on["target"] == off["target"]
    t = on["target"]
    pairs.append((on, off, t))
rows = []
for on, off, t in pairs:
    name = CELLNAME[on["cell"]] + ("" if not on["cell"].startswith("(a)") else f"（{t}）")
    rows.append(" & ".join([name, f"{on['first_try_good']}/3 \\,|\\, {off['first_try_good']}/3",
                            f"{on['reached_good']}/3 \\,|\\, {off['reached_good']}/3",
                            f"{wtg(on)} \\,|\\, {wtg(off)}",
                            f"{f2(on['median_deploy'] / G2[t])} \\,|\\, {f2(off['median_deploy'] / G2[t])}"]) + r" \\")
put("tab_concl", "\n".join(rows))
on_w = [p[0]["median_search_wall"] for p in pairs]
off_w = [p[1]["median_search_wall"] for p in pairs]
put("on_wmin", r0(min(on_w))); put("on_wmax", r0(max(on_w))); put("off_wmin", r0(min(off_w))); put("off_wmax", r0(max(off_w)))
# best memory-on searches vs reference
best = []
for t in ("m6", "m8r1"):
    ons = [s for s in srch.values() if s["case"] == t and s["memory"]]
    b = min(ons, key=lambda s: s["final_deploy"])
    best.append((t, b["final_deploy"], G2[t]))
put("best_m6", f1(best[0][1])); put("best_m6_r", f1(best[0][2])); put("best_m8r1", f1(best[1][1])); put("best_m8r1_r", f1(best[1][2]))
put("best_pct_lo", r0(100 * (best[0][1] / best[0][2] - 1))); put("best_pct_hi", r0(100 * (best[1][1] / best[1][2] - 1)))
put("n_searches", str(len(srch)))
put("n_exp2", str(sum(1 for s in srch.values() if s["exp"] != "exp1")))

# ------------------------------------------------------------------------------------------------ per-search table
EXPN = {"exp1": "实验1 关", "exp2a-mem": "2(a) 开", "exp2a-off": "2(a) 关", "exp2b": "2(b) 开", "exp2c": "2(c) 开"}
rows, dup = [], 0
for k in sorted(srch, key=lambda k: list(srch).index(k)):
    s = srch[k]
    bank = "--" if not s["memory"] else ("bank\\_m6" if s["memory"][0].startswith("m6") else "bank\\_m8")
    dup += sum(1 for n in s["non_executed"] if n.get("duplicate"))
    rows.append(" & ".join([EXPN[s["exp"]], s["case"], str(s["rep"]), bank, cfg(s["selected"]), f1(s["final_deploy"]),
                            f2(s["speedup_vs_class_default"]), f2(s["ratio_vs_gmres200"]), str(s["executions"]),
                            f"{yn(s['first_try_accepted'])}/{yn(s['first_try_good'])}",
                            "未达到" if s["trials_to_good"] is None else str(s["trials_to_good"]),
                            "未达到" if s["wall_to_good"] is None else r0(s["wall_to_good"]), r0(s["S"])]) + r" \\")
put("tab_all", "\n".join(rows))
put("n_dup", str(dup))
put("n_infra", str(sum(1 for s in srch.values() if s["status"] != "completed")))

# references
rows = []
for c in ("m6", "m6r1", "m8", "m8r1"):
    rows.append(f"{c} & {f1(CD[c])} ({CDI[c]}) & {f1(G2[c])} ({G2I[c]}) & 失败（{refs[c]['student_default']['iterations']} 次迭代未收敛） \\\\")
put("tab_refs", "\n".join(rows))
thr = {s["case"]: s["good_threshold"] for s in srch.values()}
put("thr", "，".join(f"{c} {f2(thr[c])} s" for c in ("m6", "m6r1", "m8", "m8r1")))

# ------------------------------------------------------------------------------------------------ retrieval only
med_on = {p[0]["target"]: p[0]["median_deploy"] for p in pairs}
rows = []
for k, v in retr.items():
    _, tgt, card = k.split("__")
    src = srch[f"v1-exp1-{card.split('-')[0]}-{card.split('-')[1]}"]
    dep = "失败（预热与第 1 次测量同样失败，按规则停止）" if v["deploy"] is None else f1(v["deploy"])
    rows.append(f"{tgt} & {card} & {cfg(src['selected'])} & {dep} & {f1(med_on[tgt])} \\\\")
put("tab_retr", "\n".join(rows))
r = {k: v["deploy"] for k, v in retr.items()}
fails_m8 = sum(1 for k, v in retr.items() if k.startswith("retr__m8__") and v["deploy"] is None)
put("retr_m8_fail", str(fails_m8))
put("retr_m8_ok", f1([v for k, v in r.items() if k.startswith("retr__m8__") and v is not None][0]))
put("retr_m6", " / ".join(f1(v) for k, v in r.items() if k.startswith("retr__m6__")))
put("retr_m8r1", " / ".join(f1(v) for k, v in r.items() if k.startswith("retr__m8r1__")))
put("retr_m6r1_best", f1(min(v for k, v in r.items() if k.startswith("retr__m6r1__"))))
for t in ("m6", "m8", "m8r1", "m6r1"):
    put(f"on_{t}", f1(med_on[t]))

# ------------------------------------------------------------------------------------------------ wall + spend
wb = []
for line in (EM / "results/wall_breakdown.md").read_text().splitlines():
    p = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(p) == 9 and p[0].startswith("exp") and p[0] != "exp":
        wb.append(" & ".join([esc(p[0]), p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]]) + r" \\")
put("tab_wall", "\n".join(wb))
lat = [float(line.strip().strip("|").split("|")[5]) for line in (EM / "results/wall_breakdown.md").read_text().splitlines()
       if line.startswith("| exp") and line.strip().strip("|").split("|")[0].strip() != "exp"]
put("lat_min", r0(min(lat))); put("lat_max", r0(max(lat)))
groups = [("exp1", "实验 1（记忆关）"), ("exp2a-mem", "实验 2(a) 记忆开"), ("exp2a-off", "实验 2(a) 记忆关"),
          ("exp2b", "实验 2(b)"), ("exp2c", "实验 2(c)")]
rows, tot = [], 0.0
for g, name in groups:
    u = [s["usd"] for s in srch.values() if s["exp"] == g]
    tot += sum(u)
    rows.append(f"{name} & {len(u)} & {sum(u):.2f} \\\\")
put("tab_spend", "\n".join(rows))
put("spend", f"{tot:.2f}")
off_usd = [s["usd"] for s in srch.values() if not s["memory"]]
on_usd = [s["usd"] for s in srch.values() if s["memory"]]
put("usd_off", f2(statistics.median(off_usd))); put("usd_on_lo", f2(min(on_usd))); put("usd_on_hi", f2(max(on_usd)))
m = re.search(r"Build time ([\d.]+) s and ([\d.]+) s", progress)
put("build_m6", m.group(1)); put("build_m8", m.group(2))
src5 = [srch[f"v1-exp1-{c}"] for c in ("m6-r0", "m6-r1", "m6-r2", "m8-r1", "m8-r2")]
put("src5_usd", f2(sum(s["usd"] for s in src5))); put("src5_wall", f"{sum(s['S'] for s in src5):,.0f}")
put("overall", re.findall(r"\*\*\$(\d+\.\d\d)\*\*", plan_md)[-1])

# ------------------------------------------------------------------------------------------------ setup facts
put("model", esc(prov["model_id"])); put("effort", esc(str(prov["effort"]))); put("maxtok", str(prov["max_completion_tokens"]))
w0 = plan["workloads"][0]["contract"]
put("horizon", str(w0["proposal_budget"])); put("t_act", r0(w0["per_action_timeout_sec"])); put("t_wl", r0(w0["workload_deadline_sec"]))
put("tol", f"{w0['target_tolerance']:.0e}".replace("e-0", "e-")); put("mem_gib", str(w0["peak_memory_bytes"] // 1024 ** 3))
put("repl", r0(100 * w0["incumbent_min_relative_improvement"]))
put("plan_sha", sha_file(EM / "plans/v1.frozen.json")[:8])
put("order_seed", str(plan["order_seed"]))
put("n_m6", f"{inputs['m6']['n']:,}"); put("nnz_m6", f"{inputs['m6']['nnz']:,}")
put("cos", f"{rhs['cosine_b0_b1']:.3f}"); put("resid", f"{100 * rhs['relative_residual_of_b1_minus_alpha_b0']:.1f}")
put("b0", rhs["b0_file_sha256"][:8]); put("b1", rhs["b1_file_sha256"][:8])
put("a6", rhs["A_m6_file_sha256"][:8]); put("a8", rhs["A_m8_file_sha256"][:8])
put("seed_g", str(inputs["m8"].get("seed_g"))); put("seed_q", str(inputs["m8"].get("seed_q")))
put("m6_seed_g", str(inputs["m6"].get("seed_g")))

# ------------------------------------------------------------------------------------------------ verification
v1a = ver["1a"]
B = v1a["banks"]
put("v_ok", "全部通过" if v1a["all_searches_ok"] else "存在问题：" + esc(", ".join(v1a["problem_searches"])))
put("bank6_sha", B["bank_m6.json"]["file_sha256"][:8]); put("bank8_sha", B["bank_m8.json"]["file_sha256"][:8])
put("bank6_cards", B["bank_m6.json"]["cards_sha256_recorded"][:8]); put("bank8_cards", B["bank_m8.json"]["cards_sha256_recorded"][:8])
put("bank_mode", B["bank_m6.json"]["mode"].replace("0o", "0")); put("bank_mtime", B["bank_m6.json"]["mtime"][11:])
put("bank6_n", str(B["bank_m6.json"]["card_count"])); put("bank8_n", str(B["bank_m8.json"]["card_count"]))
put("bank6_prov", "、".join(f"{q['case']} r{q['rep']}" for q in B["bank_m6.json"]["provenance"]))
put("bank8_prov", "、".join(f"{q['case']} r{q['rep']}" for q in B["bank_m8.json"]["provenance"]))
put("prov_hash_ok", yn(all(q["search_sha256_recorded"] == q["search_sha256_now"] for b in B.values() for q in b["provenance"])))
put("schema_only", yn(all(b.get("original_differs_only_in_schema_string") for b in B.values())))
put("longest", str(max(b["longest_list_in_cards"] for b in B.values())))
exp2_starts = [x["started"] for x in v1a["searches"] if x["exp_dir"] != "exp1"]
put("first_exp2", min(exp2_starts)[11:])
put("n_req", str(sum(x["provider_requests"] for x in v1a["searches"])))
grp = {}
for x in v1a["searches"]:
    key = (x["exp_dir"], x["case"])
    grp.setdefault(key, []).append(x)
GN = {"exp1": "实验 1", "exp2a-mem": "2(a) 记忆开", "exp2a-off": "2(a) 记忆关", "exp2b": "2(b)", "exp2c": "2(c)"}
rows = []
for (e, c), xs in grp.items():
    bank = xs[0]["bank_loaded"]
    rows.append(" & ".join([GN[e], c, str(len(xs)), "--" if bank is None else esc(bank.replace(".json", "")),
                            "--" if not xs[0]["provenance_cases"] else "、".join(xs[0]["provenance_cases"]) + "（实验 1）",
                            "/".join(str(n) for n in sorted({n for x in xs for n in x["experience_cards_per_request"]})),
                            "是" if all(x["ok"] for x in xs) else "否"]) + r" \\")
put("tab_v1a", "\n".join(rows))
v1b = ver["1b"]
put("regimes", "、".join(v1b["workload_regimes_in_plan"])); put("n_exec", str(v1b["executions_total"]))
lif = [json.loads(x) for x in v1b["distinct_executed_lifecycles"]]
put("n_lif", str(len(lif)))
put("lif", "；".join("，".join(f"\\fp{{{k}={v}}}" for k, v in sorted(l.items())) for l in lif))
sig = ver["1c"]["search_path_iteration_signature_m8"]
rows = []
for k in ("gmres100", "gmres120", "gmres500"):
    xs = sig[k]
    rows.append(f"GMRES({xs[0]['materialized_krylov_dim']})+AMG & {xs[0]['materialized_krylov_dim']} & "
                f"{' / '.join(str(x['iterations']) for x in xs)} & {len(xs)} \\\\")
put("tab_sig", "\n".join(rows))
n4 = m1["4_native_solver"]
kd = [x for x in n4["setter_receipts"] if x["field"] == "solver.krylov_dim"][0]
mi = [x for x in n4["setter_receipts"] if x["field"] == "solver.max_iter"][0]
put("m1_k", str(kd["value"])); put("m1_rc", str(kd["return_code"])); put("m1_it", str(n4["iterations"]))
put("m1_maxit", str(n4["max_iter"])); put("m1_rb", str(mi["readback"])); put("m1_res", f"{n4['true_relative_residual']:.1e}")
put("m1_cycles", str(n4["restart_cycles"])); put("m1_raw", m1_raw.rstrip())
put("g100_it", str(sig["gmres100"][0]["iterations"])); put("g120_it", str(sig["gmres120"][0]["iterations"]))
put("g200_m8_it", str(G2I["m8"]))

# ------------------------------------------------------------------------------------------------ 2A/3A addendum
T = add["table"]
ARMS = [("restricted_atsolver", "restricted ATSolver"), ("model_based", "model-based"), ("smac", "SMAC"), ("random", "random")]
rows = []
for K in ("2", "8", "32"):
    rows.append(f"{K} & " + " & ".join(f"{T[K][a]['accepted']} ({T[K][a]['replay_stable']})" for a, _ in ARMS) + r" \\")
put("tab_acc", "\n".join(rows))
put("mismatch", str(len(add["summary_mismatches"]))); put("n_manifest", str(len(add["run_manifest"])))
qrows = []
for q in add["quarantine"]:
    kind = "搜索" if q["kind"] == "search" else "重放"
    qrows.append(f"{kind} & {esc(q['workload_id'])} & {esc(q['arm'])} & {esc(q['dir'])} & {yn(q['used_in_table'])} & "
                 f"{esc(q['replacement'])} \\\\")
put("tab_quar", "\n".join(qrows))
CN = {"model_based": "model-based", "smac": "SMAC", "random": "random"}
rows, carriers = [], []
for K in (2, 8, 32):
    for b in ("model_based", "smac", "random"):
        p = add["paired"][f"{K}:{b}"]
        rs = [x["ratio"] for x in p["pairs"]]
        wins, losses = sum(x < 1 for x in rs), sum(x > 1 for x in rs)
        within = sum(abs(x - 1) <= 0.05 for x in rs)
        rows.append(f"{K} & {CN[b]} & {p['both_accepted']} & {p['joint_stable']} & {p['same_preset_pairs']} / "
                    f"{p['different_preset_pairs']} & {p['reduction_pct']:.2f}\\% & {wins} / {losses} & {within} \\\\")
        if b == "model_based":
            nm = lambda m: esc(re.sub(r"^(ss|mfem)-", "", m))
            fast = sorted((x for x in p["pairs"] if x["ratio"] <= 0.80), key=lambda x: x["ratio"])
            slow = sorted((x for x in p["pairs"] if x["ratio"] >= 1.25), key=lambda x: -x["ratio"])
            carriers.append(f"{K} & {'，'.join(nm(x['matrix']) + ' ' + f2(x['ratio']) for x in fast) or '--'} & "
                            f"{'，'.join(nm(x['matrix']) + ' ' + f2(x['ratio']) for x in slow) or '--'} \\\\")
put("tab_paired", "\n".join(rows)); put("tab_carriers", "\n".join(carriers))
U = add["unsolved"]
stat = {}
exc = []
for w, ps in U.items():
    for pr, v in ps.items():
        stat[v["status"]] = stat.get(v["status"], 0) + 1
        if v["status"] != "failed under full budget":
            exc.append((w, pr, v["status"]))
cells_by_k = {K: sum(1 for w in U if w.endswith(f"rhs{K}")) for K in (2, 8, 32)}
full_cells = sum(1 for w, ps in U.items() if all(v["status"] == "failed under full budget" for v in ps.values()))
put("u_cells", str(len(U))); put("u_k", " / ".join(str(cells_by_k[K]) for K in (2, 8, 32)))
put("u_mats", str(len({w.split("::")[0] for w in U})))
put("u_full", str(stat.get("failed under full budget", 0))); put("u_trunc", str(stat.get("failed only under a truncated budget", 0)))
put("u_untried", str(stat.get("untried", 0))); put("u_presets", str(sum(stat.values()))); put("u_fullcells", str(full_cells))
SN = {"failed only under a truncated budget": "仅在截断预算下失败", "untried": "任何臂均未尝试"}
put("tab_exc", "\n".join(f"{esc(w)} & {esc(pr)} & {SN[s]} \\\\" for w, pr, s in exc))
rows = []
ci_pos = []
for K in (2, 8, 32):
    for b in ("model_based", "smac", "random"):
        o = addd["contrasts"][f"{K}:{b}"]
        lo, hi = o["ci_reduction_pct"]
        if b == "model_based" and lo > 0:
            ci_pos.append(str(K))
        rows.append(f"{K} & {CN[b]} & {o['joint']} / {o['original_joint']} & {o['reduction_pct']:.1f}\\% & "
                    f"[{lo:.1f}, {hi:.1f}] & {o['original_reduction_pct']:.1f}\\% & {o['same_preset']} \\\\")
put("tab_d", "\n".join(rows))
mb = [addd["contrasts"][f"{K}:model_based"] for K in (2, 8, 32)]
put("d_mb", " / ".join(f"{o['reduction_pct']:.1f}" for o in mb))
put("d_mb_orig", " / ".join(f"{o['original_reduction_pct']:.1f}" for o in mb))
put("d_smac", " / ".join(f"{addd['contrasts'][f'{K}:smac']['reduction_pct']:.0f}" for K in (2, 8, 32)))
put("d_rand", " / ".join(f"{addd['contrasts'][f'{K}:random']['reduction_pct']:.0f}" for K in (2, 8, 32)))
put("d_cipos", "、".join(ci_pos) if ci_pos else "无")
put("d_items", str(len(addd["item_medians"]))); put("d_unstable", esc(", ".join(addd["unstable_items"])))
put("n_paired_ok", str(sum(1 for k, p in add["paired"].items() if abs(p["ratio"] - p["student_summary_ratio"]) < 1e-12)))

# ------------------------------------------------------------------------------------------------ render
tpl = (Path(__file__).parent / "summary_zh_template.tex").read_text()
parts = re.split(r"(\\begin\{Verbatim\}.*?\\end\{Verbatim\})", tpl, flags=re.S)
for i in range(0, len(parts), 2):
    parts[i] = re.sub(r'"([^"\n]*)"', "“\\1”", parts[i])
tpl = "".join(parts)
for k, v in V.items():
    tpl = tpl.replace(f"<<{k}>>", v)
left = re.findall(r"<<[a-zA-Z0-9_]+>>", tpl)
if left:
    raise SystemExit(f"unfilled placeholders: {sorted(set(left))}")
OUT.write_text(tpl)
print(f"wrote {OUT} ({len(V)} values)")
