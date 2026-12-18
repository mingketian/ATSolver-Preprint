from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmwrite

from agentic_solver.formal_protocol.manifest import canonical_sha256


ROOT = Path(__file__).resolve().parents[1]


def _load_script(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _one_mfem_population() -> dict:
    source = json.loads(
        (
            ROOT
            / "study/four_contributions_v3/population/"
            "research_v1.population.candidate.json"
        ).read_text(encoding="utf-8")
    )
    row = dict(
        next(row for row in source["rows"] if row["generator"] == "mfem_assembly")
    )
    # The checked-in population may already contain a verified local MFEM
    # assembly.  Reconstruct the pre-assembly state so this unit fixture does
    # not inherit machine-local dimensions or hashes.
    for field in ("shape", "stored_nnz", "nnz", "numerical_nnz", "prepared_input"):
        row.pop(field, None)
    row["freeze_blockers"] = ["mfem_assembly_not_built"]
    payload = {
        **source,
        "case_count": 1,
        "base_problem_count": 1,
        "family_group_count": 1,
        "generator_counts": {"mfem_assembly": 1},
        "split_counts": {"main": 1},
        "freeze_blockers": ["mfem_assembly_not_built"],
        "rows": [row],
    }
    payload.pop("mfem_input_preparation", None)
    payload.pop("candidate_sha256", None)
    payload["candidate_sha256"] = canonical_sha256(payload)
    return payload


def test_mfem_preparation_clears_only_verified_input_blocker(
    monkeypatch, tmp_path: Path
) -> None:
    module = _load_script(
        "scripts/prepare_advisor_mfem_inputs.py", "prepare_advisor_mfem_inputs"
    )
    export = tmp_path / "export"
    export.mkdir()
    mmwrite(export / "matrix.mtx", sparse.eye(3, format="csr"))
    np.savetxt(export / "rhs.txt", np.ones(3))
    (export / "metadata.json").write_text('{"unit":true}\n', encoding="utf-8")
    monkeypatch.setattr(module, "prepare_mfem_case", lambda **_kwargs: export)

    prepared = module.prepare_population(
        _one_mfem_population(),
        output_root=tmp_path / "unused",
        executable=tmp_path / "unused-binary",
    )

    row = prepared["rows"][0]
    assert prepared["freeze_blockers"] == []
    assert row["freeze_blockers"] == []
    assert row["shape"] == [3, 3]
    assert row["nnz"] == 3
    assert len(row["prepared_input"]["matrix_sha256"]) == 64
    assert prepared["candidate_sha256"] == canonical_sha256(
        {key: value for key, value in prepared.items() if key != "candidate_sha256"}
    )


def test_input_check_requires_each_prepared_mfem_export(tmp_path: Path) -> None:
    module = _load_script(
        "tools/check_population_inputs.py", "check_population_inputs"
    )
    population = tmp_path / "population.json"
    population.write_text(json.dumps(_one_mfem_population()), encoding="utf-8")
    binary = tmp_path / "atsolver-mfem-assemble"
    binary.write_text("unit\n", encoding="utf-8")

    result = module.check(
        population,
        suitesparse_root=None,
        mfem_binary=binary,
        mfem_root=tmp_path / "missing-exports",
    )

    assert result["status"] == "inputs_missing"
    assert result["missing_count"] == 1
    assert "prepared MFEM export is missing" in result["missing"][0]["reason"]
