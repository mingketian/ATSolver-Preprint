#!/usr/bin/env python3
"""Retrieval-only items: each bank card's verified incumbent configuration, run as-is on a target (no LLM adaptation).

Usage: retr_items.py OUT.json BANK.json:TARGET [BANK.json:TARGET ...]
The incumbent is the card's `verified_incumbent_order` execution; it is rebuilt as a FormalActionProposal with the same
lifecycle (build, zero initial guess) and keyed retr__<target>__<bank-source case>-r<rep>.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256  # noqa: E402
from agentic_solver.formal_protocol.schemas import FormalActionProposal  # noqa: E402
from agentic_linear_solver.hypre_native_backend import normalize_configuration  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1])
    items = json.loads(out.read_text()) if out.exists() else []
    have = {it["key"] for it in items}
    for spec in sys.argv[2:]:
        bank_path, target = spec.rsplit(":", 1)
        bank = json.loads(Path(bank_path).read_text())
        for card, prov in zip(bank["cards"], bank["provenance"]):
            e = card["executions"][card["verified_incumbent_order"] - 1]
            a = e["action"]
            conf = a["local_parameters"]["configuration"]
            solver = dict(conf["solver"], method=a["solver"])
            fam = a["preconditioner"]
            prec = {"family": fam, **({fam: conf["preconditioner"][fam]} if fam != "none" else {})}
            lifecycle = {k: e["lifecycle"][k] for k in ("initial_guess", "setup_operation", "rhs_per_setup",
                                                        "native_rhs_block_size", "krylov_recycle_dimension")}
            p = FormalActionProposal.model_validate({"kind": "action", "action": {
                "execution_platform": "autopcg_native_v1", "backend": a["backend"],
                "configuration": normalize_configuration({"solver": solver, "preconditioner": prec}, trusted_spd=False)},
                "lifecycle": lifecycle})
            key = f"retr__{target}__{prov['case']}-r{prov['rep']}"
            if key in have:
                continue
            items.append({"key": key, "case": target, "arm": "retrieval_only", "proposal": p.model_dump(mode="json"),
                          "proposal_sha256": formal_proposal_sha256(p), "bank": bank_path,
                          "bank_cards_sha256": bank["cards_sha256"]})
            have.add(key)
    out.write_text(json.dumps(items, indent=1))
    print(len(items), "items:", [it["key"] for it in items])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
