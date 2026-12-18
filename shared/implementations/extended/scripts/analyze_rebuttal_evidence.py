#!/usr/bin/env python3
"""Reproduce historical cost analyses from shipped, hash-verified public extracts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_rebuttal_evidence import assert_public, digest, read_rows
from agentic_solver.formal_protocol.rebuttal_cost_analysis import (
    analyze_cost_document, audit_e5_donor, import_historical_archive, import_original_rmw,
    prepare_e5_bank_ledger,
)

DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "configs/rebuttal/evidence"


def verify_bundle(bundle: Path) -> dict:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "atsolver-public-historical-evidence-v1":
        raise ValueError("Unsupported public evidence manifest")
    assert_public(manifest)
    names = set()
    for source in manifest["files"]:
        name = source["file"]
        if Path(name).name != name or name in names:
            raise ValueError("Unsafe or duplicate public evidence filename")
        names.add(name)
        path = bundle / name
        if digest(path) != source["sha256"] or path.stat().st_size != source["bytes"]:
            raise ValueError(f"Public evidence extract changed: {name}")
        rows = read_rows(path)
        if len(rows) != source["rows"]:
            raise ValueError(f"Public evidence row count changed: {name}")
        assert_public(rows)
    expected = {f"{study}_{kind}.jsonl" for study in ("e1", "e5") for kind in ("runs", "replays", "settings")}
    expected.update({f"rmw_{name}.csv" for name in ("atsolver", "direct_best_of_n", "expert_guided_best_of_n")})
    expected.update({"e5_donor_probes.csv", "e5_donor_replays.csv"})
    if names != expected:
        raise ValueError("Public historical evidence bundle is incomplete")
    return manifest


def analyze_bundle(bundle: Path, output: Path) -> None:
    manifest = verify_bundle(bundle)
    if output.exists():
        raise ValueError("Output exists; choose a new analysis directory")
    output.mkdir(parents=True)
    def save(name: str, value: dict) -> Path:
        path = output / name
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return path
    for study, arms, conditions in (("e1", ("agent", "best_of_6"), ("G_knowledge", "G_knowledge")),
                                    ("e5", ("agent", "agent"), ("G_knowledge_compatible_probe", "G_knowledge"))):
        document = import_historical_archive(*[bundle / f"{study}_{kind}.jsonl" for kind in ("runs", "replays", "settings")],
            experiment=study.upper(), arm_a=arms[0], arm_b=arms[1], condition_a=conditions[0], condition_b=conditions[1])
        path = save(f"{study}_input.json", document)
        save(f"{study}_report.json", analyze_cost_document(document))
        if study == "e5":
            save("e5_bank_pending.json", prepare_e5_bank_ledger(path))
    for control in ("direct_best_of_n", "expert_guided_best_of_n"):
        document = import_original_rmw([bundle / "rmw_atsolver.csv", bundle / f"rmw_{control}.csv"],
                                  arm_a="structured_free_parent", arm_b="independent_best_of_n")
        save(f"rmw_{control}_input.json", document)
        save(f"rmw_{control}_report.json", analyze_cost_document(document))
    save("e5_donor_report.json", audit_e5_donor(bundle / "e5_donor_probes.csv", bundle / "e5_donor_replays.csv"))
    save("public_evidence_verification.json", {"verified_extract_count": len(manifest["files"]),
        "manifest_sha256": digest(bundle / "manifest.json"), "recipient_scope": manifest["recipient_scope"],
        "unknowns_preserved": manifest["unknowns_preserved"], "not_new_results": True})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    analyze_bundle(args.bundle, args.output)
    print(f"Historical evidence reports written to {args.output}; missing costs remain unknown.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
