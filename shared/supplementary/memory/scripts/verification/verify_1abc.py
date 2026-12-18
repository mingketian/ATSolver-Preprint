#!/usr/bin/env python3
"""Read-only verification of the explore-memory study (2026-11-14, no reruns, no API).

1a  bank separation: which bank each search loaded, bank provenance, bank hashes vs. what each search recorded,
    which experience cards actually reached the model (parsed from every logged provider request), bank file
    mode/mtime vs. Exp 2 start times.
1b  no carried-over solver state: lifecycle of every executed proposal (setup_operation, initial_guess, recycling),
    workload regime, and the field set of every bank card (only action projection + scalar outcomes).
1c  the instrumented restart>100 record and the search-path iteration signature (restart 100/120/500 on m8).

Usage: STUDENT_SRC=<working copy>/run_ATSolver/src python verify_1abc.py EXPLORE_DIR OUT.json
Reads only; writes OUT.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.environ["STUDENT_SRC"])
from agentic_solver.formal_protocol.manifest import canonical_sha256  # noqa: E402

E = Path(sys.argv[1])
OUT = Path(sys.argv[2])
EXPECTED = {("exp1", None): None, ("exp2a-off", None): None,
            ("exp2a-mem", "m6r1"): ("bank_m6.json", "m6"), ("exp2a-mem", "m8r1"): ("bank_m8.json", "m8"),
            ("exp2b", "m6"): ("bank_m8.json", "m8"), ("exp2c", "m8"): ("bank_m6.json", "m6")}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ts(x: float) -> str:
    return datetime.fromtimestamp(x).isoformat(timespec="seconds")


def experience_cards(obj):
    if isinstance(obj, dict):
        if obj.get("kind") == "experience" and "executions" in obj:
            yield obj
        for v in obj.values():
            yield from experience_cards(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from experience_cards(v)


def card_keys(obj, prefix=""):
    keys = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(prefix + k)
            keys |= card_keys(v, prefix + k + ".")
    elif isinstance(obj, list):
        for v in obj:
            keys |= card_keys(v, prefix + "[].")
    return keys


def longest_list(obj):
    if isinstance(obj, dict):
        return max([longest_list(v) for v in obj.values()] or [0])
    if isinstance(obj, list):
        return max([len(obj)] + [longest_list(v) for v in obj])
    return 0


banks = {}
for name in ("bank_m6.json", "bank_m8.json"):
    p = E / "memory" / name
    doc = json.loads(p.read_text())
    st = p.stat()
    banks[name] = {
        "file_sha256": sha(p), "mode": oct(stat.S_IMODE(st.st_mode)), "mtime": ts(st.st_mtime),
        "cards_sha256_recorded": doc["cards_sha256"], "cards_sha256_recomputed": canonical_sha256(doc["cards"]),
        "card_count": len(doc["cards"]),
        "card_sha256s": [canonical_sha256(c) for c in doc["cards"]],
        "provenance": [{"case": q["case"], "rep": q["rep"], "search_dir": q["search_dir"],
                        "search_sha256_recorded": q["search_sha256"],
                        "search_sha256_now": sha(E.parents[1] / q["search_dir"] / "search.json")
                        if (E.parents[1] / q["search_dir"] / "search.json").exists() else None}
                       for q in doc["provenance"]],
        "card_field_paths": sorted(set().union(*(card_keys(c) for c in doc["cards"]))),
        "longest_list_in_cards": longest_list(doc["cards"]),
    }
    # the pre-rename original (schema string only) for the record
    orig = E / "superseded/banks_schema_name" / name
    if orig.exists():
        o = json.loads(orig.read_text())
        renamed = json.loads(json.dumps(o["cards"]).replace("atsolver.explore-experience-table.v1",
                                                            "atsolver.experience-table.v1"))
        banks[name]["original_differs_only_in_schema_string"] = canonical_sha256(renamed) == doc["cards_sha256"]

rows, problems = [], []
for sj in sorted(E.glob("runs/v1/*/*/search.json")):
    exp_dir = sj.parent.parent.name
    row = json.loads(sj.read_text())
    started = json.loads((sj.parent / "started.json").read_text())["started"]
    case = row["case"]
    key = (exp_dir, case) if (exp_dir, case) in EXPECTED else (exp_dir, None)
    expected = EXPECTED[key]
    mem = row.get("memory_file")
    bank = Path(mem).name if mem else None
    prov_cases = sorted({q["case"] for q in row["memory_provenance"]})
    prov_dirs = sorted({q["search_dir"] for q in row["memory_provenance"]})
    # cards that actually reached the model, from every logged provider request of this search
    sent = []
    for line in (sj.parent / "provider_audit.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("event") != "request":
            continue
        user = [m for m in e["messages"] if m["role"] == "user"]
        payload = json.loads(user[-1]["content"]) if isinstance(user[-1]["content"], str) else user[-1]["content"]
        sent.append(sorted(canonical_sha256(c) for c in experience_cards(payload)))
    sent_sets = {tuple(s) for s in sent}
    r = {"search": sj.parent.name, "exp_dir": exp_dir, "case": case, "rep": row["repetition"],
         "started": ts(started), "bank_loaded": bank, "memory_cards_sha256": row.get("memory_cards_sha256"),
         "provenance_cases": prov_cases, "provenance_dirs": prov_dirs, "provider_requests": len(sent),
         "experience_cards_per_request": sorted({len(s) for s in sent})}
    ok = True
    if expected is None:
        ok &= bank is None and not prov_cases and sent_sets == {()}
    else:
        bname, donor = expected
        b = banks[bname]
        ok &= bank == bname and prov_cases == [donor]
        ok &= all(d.startswith("experiments/explore_memory/runs/v1/exp1/") for d in prov_dirs)
        ok &= row["memory_cards_sha256"] == b["cards_sha256_recorded"] == b["cards_sha256_recomputed"]
        ok &= sent_sets == {tuple(sorted(b["card_sha256s"]))}
        r["bank_mtime_before_start"] = b["mtime"] < ts(started)
        ok &= r["bank_mtime_before_start"]
    r["ok"] = bool(ok)
    if not ok:
        problems.append(sj.parent.name)
    # 1b: lifecycle of every executed proposal
    res = row["search"]["result"]
    pp = {p["proposal_index"]: p for p in res["private_proposals"]}
    lif = [pp[x["source_proposal_index"]]["proposal"]["lifecycle"] for x in res["run"]["executions"]]
    r["executions"] = len(lif)
    r["lifecycles"] = sorted({json.dumps(l, sort_keys=True) for l in lif})
    r["regime"] = res.get("regime")
    rows.append(r)

lifecycles = sorted({l for r in rows for l in r["lifecycles"]})
plan = json.loads((E / "plans/v1.frozen.json").read_text())
regimes = sorted({w["contract"]["regime"] for w in plan["workloads"]})

m1 = json.loads((E / "m1/instrumented_gmres150_m8.json").read_text())
sig = {}
for k in ("gmres100", "gmres120", "gmres500"):
    d = E / f"m1/m8__m1_{k}_amg"
    sig[k] = []
    for f in sorted(d.glob("replay-*.json")):
        x = json.loads(f.read_text())
        kd = x["replay"]["result"]["private_proposals"][0]["materialized_workflow"]["options"]["native_configuration"]["solver"]["krylov_dim"]
        sig[k].append({"file": f.name, "materialized_krylov_dim": kd, "iterations": x["iteration_count"],
                       "accepted": x.get("accepted")})

out = {"generated": datetime.now().isoformat(timespec="seconds"), "explore_dir": str(E),
       "1a": {"all_searches_ok": not problems, "problem_searches": problems, "search_count": len(rows),
              "banks": banks, "searches": rows},
       "1b": {"workload_regimes_in_plan": regimes, "distinct_executed_lifecycles": lifecycles,
              "executions_total": sum(r["executions"] for r in rows)},
       "1c": {"instrumented": m1, "search_path_iteration_signature_m8": sig}}
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps({"1a_ok": not problems, "problems": problems, "searches": len(rows),
                  "banks": {k: {kk: v[kk] for kk in ("file_sha256", "mode", "mtime", "card_count", "longest_list_in_cards",
                                                     "original_differs_only_in_schema_string")}
                            for k, v in banks.items()},
                  "cards_hash_match": {k: v["cards_sha256_recorded"] == v["cards_sha256_recomputed"] for k, v in banks.items()},
                  "prov_search_hash_match": {k: all(q["search_sha256_recorded"] == q["search_sha256_now"] for q in v["provenance"]) for k, v in banks.items()},
                  "regimes": regimes, "lifecycles": lifecycles, "executions": out["1b"]["executions_total"],
                  "sig": {k: [(s["materialized_krylov_dim"], s["iterations"]) for s in v] for k, v in sig.items()}}, indent=1))
