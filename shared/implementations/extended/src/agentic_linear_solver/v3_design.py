from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp


V3_POLICY_SCHEMA_VERSION = "atsolver-policy-v3"
V3_SELECTION_SCHEMA_VERSION = "atsolver-v3-matrix-selection-v1"
V3_REGISTRY_SCHEMA_VERSION = "atsolver-v3-supersession-registry-v1"
V3_DRY_PLAN_SCHEMA_VERSION = "atsolver-v3-dry-plan-v1"

SOLVER_CONFIGS: tuple[str, ...] = (
    "cg",
    "minres",
    "gmres20",
    "gmres40",
    "gmres80",
    "lgmres",
    "bicgstab",
)
NONSYMMETRIC_SOLVER_CONFIGS: tuple[str, ...] = (
    "gmres20",
    "gmres40",
    "gmres80",
    "lgmres",
    "bicgstab",
)
PRECONDITIONERS: tuple[str, ...] = (
    "none",
    "jacobi",
    "superlu_ilu",
    "pyamg",
)
STRENGTHS: tuple[str, ...] = ("cheap", "balanced", "robust")
FACTOR_ORDERINGS: tuple[str, ...] = (
    "NATURAL",
    "COLAMD",
    "MMD_ATA",
    "MMD_AT_PLUS_A",
)
ASSEMBLED_SCALINGS: tuple[str, ...] = ("none", "diagonal_equilibration")

LEGAL_CLASSES: tuple[str, ...] = (
    "assembled_spd",
    "assembled_symmetric_indefinite",
    "assembled_nonsymmetric",
    "matrix_free_spd",
    "matrix_free_nonsymmetric",
)

ILU_PRESETS: dict[str, dict[str, Any]] = {
    "cheap": {"ilu_drop_tol": 1e-2, "ilu_fill_factor": 4.0},
    "balanced": {"ilu_drop_tol": 1e-3, "ilu_fill_factor": 8.0},
    "robust": {"ilu_drop_tol": 1e-4, "ilu_fill_factor": 12.0},
}
AMG_PRESETS: dict[str, dict[str, Any]] = {
    "cheap": {"amg_cycle": "V", "amg_max_levels": 4, "amg_max_coarse": 100},
    "balanced": {
        "amg_cycle": "V",
        "amg_max_levels": 10,
        "amg_max_coarse": 20,
    },
    "robust": {"amg_cycle": "W", "amg_max_levels": 25, "amg_max_coarse": 10},
}

_TOP_LEVEL_REQUIRED_KEYS = frozenset({"parent_id", "configuration"})
_TOP_LEVEL_ALLOWED_KEYS = frozenset({"parent_id", "configuration", "rationale"})
_CONFIGURATION_KEYS = frozenset(
    {"solver", "preconditioner", "strength", "factor_ordering", "scaling"}
)
_BANNED_PUBLIC_PROBLEM_CARD_KEYS = frozenset(
    {
        "name",
        "problem_name",
        "family",
        "source",
        "group",
        "generator",
        "generator_parameters",
        "tags",
        "description",
        "fingerprint",
        "matrix_sha256",
        "rhs_seed",
        "suite",
        "suites",
        "page_url",
        "archive_url",
        "solver_hint",
        "historical_policy",
        "oracle",
    }
)


class V3DesignError(ValueError):
    """Raised when a frozen v3 design contract is violated."""


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def raw_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_csr_sha256(value: Any) -> str:
    """Hash a real CSR matrix using a platform-independent byte contract."""

    matrix = sp.csr_matrix(value)
    if np.iscomplexobj(matrix.data):
        if np.any(np.asarray(matrix.data).imag != 0):
            raise V3DesignError("v3 canonical CSR does not support complex values")
        matrix.data = np.asarray(matrix.data).real
    matrix = matrix.astype(np.dtype("<f8"), copy=False)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if not np.all(np.isfinite(matrix.data)):
        raise V3DesignError("v3 canonical CSR contains non-finite values")
    digest = hashlib.sha256()
    digest.update(b"atsolver-canonical-csr-v1\0")
    digest.update(np.asarray(matrix.shape, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(matrix.indptr, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(matrix.indices, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(matrix.data, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def canonical_array_sha256(value: Any) -> str:
    array = np.asarray(value)
    if np.iscomplexobj(array):
        if np.any(array.imag != 0):
            raise V3DesignError("v3 canonical array does not support complex values")
        array = array.real
    array = np.ascontiguousarray(array, dtype=np.dtype("<f8"))
    if not np.all(np.isfinite(array)):
        raise V3DesignError("v3 canonical array contains non-finite values")
    digest = hashlib.sha256()
    digest.update(b"atsolver-canonical-array-v1\0")
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes(order="C"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _solver_names_for_class(legal_class: str) -> tuple[str, ...]:
    if legal_class not in LEGAL_CLASSES:
        raise V3DesignError(f"unknown legal_class {legal_class!r}")
    if legal_class.endswith("nonsymmetric"):
        return NONSYMMETRIC_SOLVER_CONFIGS
    if legal_class == "assembled_symmetric_indefinite":
        return tuple(name for name in SOLVER_CONFIGS if name != "cg")
    return SOLVER_CONFIGS


def _cell_id(configuration: Mapping[str, Any]) -> str:
    return "v3-" + canonical_sha256(dict(configuration))[:16]


def _configuration(
    *,
    solver: str,
    preconditioner: str,
    strength: str | None,
    factor_ordering: str | None,
    scaling: str,
) -> dict[str, Any]:
    return {
        "solver": solver,
        "preconditioner": preconditioner,
        "strength": strength,
        "factor_ordering": factor_ordering,
        "scaling": scaling,
    }


def enumerate_legal_configurations(
    legal_class: str, *, jacobi_available: bool = True
) -> tuple[dict[str, Any], ...]:
    solvers = _solver_names_for_class(legal_class)
    matrix_free = legal_class.startswith("matrix_free")
    scalings = ("none",) if matrix_free else ASSEMBLED_SCALINGS
    cells: list[dict[str, Any]] = []

    for solver in solvers:
        pointwise = ("none", "jacobi") if jacobi_available else ("none",)
        for preconditioner in pointwise:
            for scaling in scalings:
                cells.append(
                    _configuration(
                        solver=solver,
                        preconditioner=preconditioner,
                        strength=None,
                        factor_ordering=None,
                        scaling=scaling,
                    )
                )

    if not matrix_free:
        for solver in NONSYMMETRIC_SOLVER_CONFIGS:
            if solver not in solvers:
                continue
            for strength in STRENGTHS:
                for factor_ordering in FACTOR_ORDERINGS:
                    for scaling in scalings:
                        cells.append(
                            _configuration(
                                solver=solver,
                                preconditioner="superlu_ilu",
                                strength=strength,
                                factor_ordering=factor_ordering,
                                scaling=scaling,
                            )
                        )
        for solver in solvers:
            for strength in STRENGTHS:
                for scaling in scalings:
                    cells.append(
                        _configuration(
                            solver=solver,
                            preconditioner="pyamg",
                            strength=strength,
                            factor_ordering=None,
                            scaling=scaling,
                        )
                    )

    by_id: dict[str, dict[str, Any]] = {}
    for configuration in cells:
        cell_id = _cell_id(configuration)
        if cell_id in by_id:
            raise AssertionError("v3 configuration hash collision")
        by_id[cell_id] = {"cell_id": cell_id, "configuration": configuration}
    return tuple(by_id[key] for key in sorted(by_id))


def _require_exact_keys(value: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    unknown = sorted(set(value) - expected)
    missing = sorted(expected - set(value))
    if unknown or missing:
        details: list[str] = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unknown:
            details.append("unknown " + ", ".join(unknown))
        raise V3DesignError(f"{label} has " + "; ".join(details))


def normalize_v3_payload(
    payload: Mapping[str, Any],
    *,
    legal_class: str,
    allow_parent: bool,
    jacobi_available: bool = True,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise V3DesignError("v3 response must be a JSON object")
    unknown = sorted(set(payload) - _TOP_LEVEL_ALLOWED_KEYS)
    missing = sorted(_TOP_LEVEL_REQUIRED_KEYS - set(payload))
    if unknown or missing:
        details: list[str] = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unknown:
            details.append("unknown " + ", ".join(unknown))
        raise V3DesignError("v3 response has " + "; ".join(details))
    parent_id = payload.get("parent_id")
    if parent_id is not None and (not isinstance(parent_id, str) or not parent_id.strip()):
        raise V3DesignError("parent_id must be null or a non-empty string")
    if parent_id is not None and not allow_parent:
        raise V3DesignError("parent_id is not allowed in this arm")
    rationale = payload.get("rationale", "")
    if not isinstance(rationale, str) or len(rationale) > 240:
        raise V3DesignError("rationale must be a string of at most 240 characters")
    configuration = payload.get("configuration")
    if not isinstance(configuration, Mapping):
        raise V3DesignError("configuration must be a JSON object")
    _require_exact_keys(configuration, _CONFIGURATION_KEYS, "configuration")
    canonical = {
        "solver": configuration.get("solver"),
        "preconditioner": configuration.get("preconditioner"),
        "strength": configuration.get("strength"),
        "factor_ordering": configuration.get("factor_ordering"),
        "scaling": configuration.get("scaling"),
    }
    legal = {
        item["cell_id"]: item["configuration"]
        for item in enumerate_legal_configurations(
            legal_class, jacobi_available=jacobi_available
        )
    }
    cell_id = _cell_id(canonical)
    if legal.get(cell_id) != canonical:
        raise V3DesignError(
            "configuration is outside the frozen legal grid for " + legal_class
        )
    return {
        "schema_version": V3_POLICY_SCHEMA_VERSION,
        "parent_id": parent_id.strip() if isinstance(parent_id, str) else None,
        "cell_id": cell_id,
        "configuration": canonical,
        "rationale": rationale,
    }


def configuration_to_legacy_plan(configuration: Mapping[str, Any]) -> dict[str, Any]:
    solver_config = str(configuration["solver"])
    if solver_config.startswith("gmres"):
        solver = "gmres"
        restart = int(solver_config.removeprefix("gmres"))
    else:
        solver = solver_config
        restart = None
    action: dict[str, Any] = {
        "solver": solver,
        "preconditioner": {
            "superlu_ilu": "ilu",
            "pyamg": "amg",
        }.get(str(configuration["preconditioner"]), str(configuration["preconditioner"])),
        "rtol": 1e-6,
        "atol": 0.0,
        "maxiter": 1000,
    }
    if restart is not None:
        action["restart"] = restart
    if solver == "lgmres":
        action["solver_options"] = {"lgmres_inner_m": 30, "lgmres_outer_k": 3}
    strength = configuration.get("strength")
    preconditioner = str(configuration["preconditioner"])
    if preconditioner == "superlu_ilu":
        options = {
            **ILU_PRESETS[str(strength)],
            "ilu_permc_spec": str(configuration["factor_ordering"]),
            "ilu_drop_rule": "basic,area",
            "ilu_diag_pivot_thresh": 0.01,
            "ilu_relax": 1,
            "ilu_panel_size": 10,
        }
        action["preconditioner_options"] = options
    elif preconditioner == "pyamg":
        action["preconditioner_options"] = {
            **AMG_PRESETS[str(strength)],
            "amg_symmetry": "auto",
        }
    return {
        "schema_version": "atsolver-policy-v3-runtime",
        "diagnostics": {"require_spd_check": True, "allow_direct": False},
        "preprocess": {"scaling": str(configuration["scaling"])},
        "primary": action,
        "fallbacks": [],
        "rationale": "v3 campaign cell",
    }


def anonymous_problem_card(
    public_features: Mapping[str, Any],
    *,
    resource_condition: Mapping[str, Any],
    search_budget: Mapping[str, Any],
) -> dict[str, Any]:
    leaks: set[str] = set()

    def inspect(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                normalized = str(key).casefold()
                if normalized in _BANNED_PUBLIC_PROBLEM_CARD_KEYS:
                    leaks.add(normalized)
                inspect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                inspect(item)

    inspect(public_features)
    inspect(resource_condition)
    inspect(search_budget)
    leaks = set(sorted(leaks))
    if leaks:
        raise V3DesignError("public problem features contain forbidden keys: " + ", ".join(sorted(leaks)))
    card = {
        "schema_version": "atsolver-v3-anonymous-problem-card-v1",
        "features": dict(public_features),
        "resource_condition": dict(resource_condition),
        "search_budget": dict(search_budget),
    }
    return {**card, "card_sha256": canonical_sha256(card)}


@dataclass(frozen=True)
class UFStatsSnapshot:
    matrix_count: int
    revision: str
    rows: tuple[dict[str, Any], ...]
    raw_sha256: str


_UFSTATS_FIELDS = (
    "group",
    "name",
    "rows",
    "cols",
    "nnz",
    "is_real",
    "is_binary",
    "is_nd",
    "posdef",
    "pattern_symmetry",
    "numerical_symmetry",
    "kind",
    "nentries",
)


def parse_ufstats_snapshot(path: Path) -> UFStatsSnapshot:
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) < 3:
        raise V3DesignError("SuiteSparse metadata snapshot is truncated")
    try:
        count = int(raw_lines[0])
    except ValueError as exc:
        raise V3DesignError("SuiteSparse metadata count is invalid") from exc
    reader = csv.DictReader(raw_lines[2:], fieldnames=_UFSTATS_FIELDS)
    rows: list[dict[str, Any]] = []
    for matrix_id, raw in enumerate(reader, start=1):
        if None in raw or any(raw[field] is None for field in _UFSTATS_FIELDS):
            raise V3DesignError(f"SuiteSparse metadata row {matrix_id} is malformed")
        rows.append(
            {
                "matrix_id": matrix_id,
                "group": str(raw["group"]),
                "name": str(raw["name"]),
                "rows": int(str(raw["rows"])),
                "cols": int(str(raw["cols"])),
                "nnz": int(str(raw["nnz"])),
                "is_real": bool(int(str(raw["is_real"]))),
                "is_binary": bool(int(str(raw["is_binary"]))),
                "is_nd": bool(int(str(raw["is_nd"]))),
                "posdef": int(str(raw["posdef"])),
                "pattern_symmetry": float(str(raw["pattern_symmetry"])),
                "numerical_symmetry": float(str(raw["numerical_symmetry"])),
                "kind": str(raw["kind"]),
                "nentries": int(str(raw["nentries"])),
            }
        )
    if count != len(rows):
        raise V3DesignError(
            f"SuiteSparse snapshot declares {count} matrices but contains {len(rows)}"
        )
    return UFStatsSnapshot(count, raw_lines[1], tuple(rows), raw_sha256(path))


def metadata_row_by_identity(
    snapshot: UFStatsSnapshot, group: str, name: str
) -> dict[str, Any]:
    hits = [row for row in snapshot.rows if row["group"] == group and row["name"] == name]
    if len(hits) != 1:
        raise V3DesignError(
            f"SuiteSparse identity {group}/{name} has {len(hits)} metadata rows"
        )
    return dict(hits[0])


def deterministic_rank(seed: str, rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ranked: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        item = dict(row)
        identity = f"{item['matrix_id']}:{item['group']}/{item['name']}"
        rank = hashlib.sha256(f"{seed}:{identity}".encode("utf-8")).hexdigest()
        ranked.append((rank, item))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])]


_A_NATURAL_KIND_MARKERS = (
    "2d/3d",
    "electromagnetics",
    "materials",
    "structural",
    "thermal",
)
_C_NATURAL_KIND_MARKERS = (
    "chemical process",
    "computational fluid dynamics",
    "fluid dynamics",
    "semiconductor device",
)


def _natural_size_bin(row: Mapping[str, Any]) -> str | None:
    rows = int(row["rows"])
    if 4_000 <= rows < 50_000:
        return "small"
    if 50_000 <= rows < 200_000:
        return "medium"
    if 200_000 <= rows <= 1_000_000:
        return "large"
    return None


def natural_metadata_candidates(
    snapshot: UFStatsSnapshot,
    *,
    family: str,
    size_bin: str,
    excluded_identities: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Return the frozen metadata-only candidate pool for one natural slot.

    The family-B pool is intentionally only a candidate pool: downloaded matrices
    still have to pass the preregistered scaling/conditioning diagnostic gate. No
    solver result may be used to admit or reject a candidate.
    """

    if family not in {"A", "B", "C", "E"}:
        raise V3DesignError(f"natural metadata selection is undefined for family {family}")
    if size_bin not in {"small", "medium", "large"}:
        raise V3DesignError(f"unknown natural size bin {size_bin}")
    excluded = set(excluded_identities)
    output: list[dict[str, Any]] = []
    for row in snapshot.rows:
        identity = f"{row['group']}/{row['name']}"
        if identity in excluded:
            continue
        if (
            row["rows"] != row["cols"]
            or not row["is_real"]
            or row["is_binary"]
            or _natural_size_bin(row) != size_bin
            or int(row["nnz"]) < 20_000
            or int(row["nnz"]) > 8_000_000
        ):
            continue
        kind = str(row["kind"]).lower()
        if family == "A":
            accepted = int(row["posdef"]) == 1 and any(
                marker in kind for marker in _A_NATURAL_KIND_MARKERS
            )
        elif family == "B":
            # Family B is defined by post-download trusted scale/conditioning
            # diagnostics. UFstats supplies only the SPD candidate gate here.
            accepted = int(row["posdef"]) == 1
        elif family == "C":
            accepted = (
                int(row["posdef"]) != 1
                and float(row["numerical_symmetry"]) < 0.999
                and any(marker in kind for marker in _C_NATURAL_KIND_MARKERS)
            )
        else:
            pattern = float(row["pattern_symmetry"])
            numerical = float(row["numerical_symmetry"])
            accepted = int(row["posdef"]) != 1 and (
                (pattern >= 0.90 and numerical <= 0.50)
                or abs(pattern - numerical) >= 0.50
            )
        if accepted:
            output.append(dict(row))
    return output


def metadata_selection_ledger(
    selection: Mapping[str, Any],
    snapshot: UFStatsSnapshot,
    *,
    excluded_identities: Iterable[str],
    alternates_per_slot: int = 8,
) -> dict[str, Any]:
    """Assign reproducible provisional identities without using solver outcomes."""

    validate_selection_manifest(selection)
    if alternates_per_slot < 1:
        raise V3DesignError("alternates_per_slot must be positive")
    seed = str(selection.get("selection_seed") or "")
    if not seed:
        raise V3DesignError("selection manifest has no selection_seed")
    excluded = set(excluded_identities)
    reserved_groups = {
        str(entry["suitesparse"]["group"])
        for entry in selection["entries"]
        if isinstance(entry, Mapping)
        and isinstance(entry.get("suitesparse"), Mapping)
        and entry.get("split") == "formal"
    }
    chosen_identities: set[str] = set(excluded)
    chosen_formal_groups = set(reserved_groups)
    slots: list[dict[str, Any]] = []
    pending = [
        entry
        for entry in selection["entries"]
        if isinstance(entry, Mapping)
        and entry.get("source_kind") == "natural"
        and "selection_slot" in entry
    ]
    # Reserve scarce formal groups before dev identities, then allocate the
    # narrowest metadata pool first. This is deterministic bipartite-greedy
    # ordering and prevents a broad medium slot from consuming the only group
    # available to a large formal slot.
    def pending_priority(entry: Mapping[str, Any]) -> tuple[int, int, str]:
        slot = str(entry["selection_slot"])
        family = str(entry["family"])
        size_bin = (
            "large" if "large" in slot else "medium" if "medium" in slot else "small"
        )
        pool_size = len(
            natural_metadata_candidates(
                snapshot,
                family=family,
                size_bin=size_bin,
                excluded_identities=excluded,
            )
        )
        return (0 if entry["split"] == "formal" else 1, pool_size, slot)

    pending.sort(key=pending_priority)
    for entry in pending:
        slot = str(entry["selection_slot"])
        family = str(entry["family"])
        size_bin = "large" if "large" in slot else "medium" if "medium" in slot else "small"
        pool = natural_metadata_candidates(
            snapshot,
            family=family,
            size_bin=size_bin,
            excluded_identities=excluded,
        )
        ranked = deterministic_rank(f"{seed}:{slot}", pool)
        available = []
        for row in ranked:
            identity = f"{row['group']}/{row['name']}"
            if identity in chosen_identities:
                continue
            if entry["split"] == "formal" and str(row["group"]) in chosen_formal_groups:
                continue
            available.append(row)
        if not available:
            raise V3DesignError(f"no eligible SuiteSparse row for slot {slot}")
        chosen = available[0]
        identity = f"{chosen['group']}/{chosen['name']}"
        chosen_identities.add(identity)
        if entry["split"] == "formal":
            chosen_formal_groups.add(str(chosen["group"]))
        slots.append(
            {
                "opaque_id": entry["opaque_id"],
                "selection_slot": slot,
                "split": entry["split"],
                "family": family,
                "size_bin": size_bin,
                "provisional_choice": chosen,
                "alternates": available[1:alternates_per_slot],
                "postdownload_gate": (
                    "trusted-spd-and-scaling-conditioning-v1"
                    if family == "B"
                    else "trusted-family-and-compatibility-v1"
                ),
            }
        )
    return {
        "schema_version": "atsolver-v3-metadata-selection-ledger-v1",
        "selection_seed": seed,
        "selection_manifest_sha256": canonical_sha256(dict(selection)),
        "official_metadata_raw_sha256": snapshot.raw_sha256,
        "official_metadata_revision": snapshot.revision,
        "solver_outcomes_used": False,
        "reserved_formal_groups": sorted(reserved_groups),
        "selected_formal_groups": sorted(chosen_formal_groups),
        "slots": slots,
    }


def validate_selection_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != V3_SELECTION_SCHEMA_VERSION:
        raise V3DesignError("unexpected v3 selection schema_version")
    entries = payload.get("entries")
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise V3DesignError("selection entries must be an array")
    seen_ids: set[str] = set()
    counts: dict[tuple[str, str], int] = {}
    natural_formal = 0
    synthetic_trap_formal = 0
    legal_counts: dict[str, int] = {}
    generated_signatures: set[str] = set()
    natural_identities: set[str] = set()
    formal_natural_groups: set[str] = set()
    canonical_fingerprints: set[str] = set()
    pending_natural_slots = 0
    for raw in entries:
        if not isinstance(raw, Mapping):
            raise V3DesignError("selection entry must be an object")
        opaque_id = str(raw.get("opaque_id") or "")
        if not opaque_id or opaque_id in seen_ids:
            raise V3DesignError("selection opaque_id must be unique and non-empty")
        seen_ids.add(opaque_id)
        split = str(raw.get("split") or "")
        family = str(raw.get("family") or "")
        source_kind = str(raw.get("source_kind") or "")
        legal_class = str(raw.get("legal_class") or "")
        if split not in {"dev", "formal"}:
            raise V3DesignError(f"invalid split for {opaque_id}")
        if family not in {"A", "B", "C", "D", "E"}:
            raise V3DesignError(f"invalid family for {opaque_id}")
        if source_kind not in {"natural", "generated"}:
            raise V3DesignError(f"invalid source_kind for {opaque_id}")
        if legal_class not in LEGAL_CLASSES:
            raise V3DesignError(f"invalid legal_class for {opaque_id}")
        independence_block = str(raw.get("independence_block_id") or "")
        if not independence_block:
            raise V3DesignError(f"missing independence_block_id for {opaque_id}")
        if source_kind == "generated":
            if not raw.get("generator") or not isinstance(raw.get("parameters"), Mapping):
                raise V3DesignError(f"generated input is not fully specified: {opaque_id}")
            signature = canonical_sha256(
                {"generator": raw["generator"], "parameters": raw["parameters"]}
            )
            if signature in generated_signatures:
                raise V3DesignError(f"duplicate generated point: {opaque_id}")
            generated_signatures.add(signature)
        else:
            suite = raw.get("suitesparse")
            if isinstance(suite, Mapping):
                identity = f"{suite.get('group')}/{suite.get('name')}"
                if identity in natural_identities:
                    raise V3DesignError(f"duplicate natural identity: {identity}")
                natural_identities.add(identity)
                if split == "formal":
                    group = str(suite.get("group") or "")
                    if group in formal_natural_groups:
                        raise V3DesignError(f"formal SuiteSparse group reused: {group}")
                    formal_natural_groups.add(group)
            elif raw.get("selection_slot"):
                pending_natural_slots += 1
            else:
                raise V3DesignError(f"natural input is neither fixed nor a slot: {opaque_id}")
        fingerprint = raw.get("canonical_operator_sha256")
        if fingerprint is not None:
            fingerprint = str(fingerprint)
            if len(fingerprint) != 64 or any(ch not in "0123456789abcdef" for ch in fingerprint):
                raise V3DesignError(f"invalid canonical operator SHA for {opaque_id}")
            if fingerprint in canonical_fingerprints:
                raise V3DesignError(f"duplicate canonical operator SHA for {opaque_id}")
            canonical_fingerprints.add(fingerprint)
        counts[(split, family)] = counts.get((split, family), 0) + 1
        legal_counts[legal_class] = legal_counts.get(legal_class, 0) + 1
        if split == "formal" and source_kind == "natural":
            natural_formal += 1
        if split == "formal" and bool(raw.get("synthetic_trap", False)):
            synthetic_trap_formal += 1
    expected = {
        ("dev", "A"): 4,
        ("dev", "B"): 4,
        ("dev", "C"): 4,
        ("dev", "D"): 0,
        ("dev", "E"): 0,
        ("formal", "A"): 10,
        ("formal", "B"): 10,
        ("formal", "C"): 10,
        ("formal", "D"): 9,
        ("formal", "E"): 9,
    }
    observed = {key: counts.get(key, 0) for key in expected}
    if observed != expected:
        raise V3DesignError(f"selection split/family counts drifted: {observed!r}")
    if len(entries) != 60:
        raise V3DesignError("selection manifest must contain exactly 60 matrices")
    if natural_formal < 29:
        raise V3DesignError("formal selection must contain at least 29 natural matrices")
    if synthetic_trap_formal > 12:
        raise V3DesignError("formal selection exceeds the 25% synthetic-trap ceiling")
    return {
        "matrix_count": len(entries),
        "dev_count": 12,
        "formal_count": 48,
        "natural_formal_count": natural_formal,
        "synthetic_trap_formal_count": synthetic_trap_formal,
        "pending_natural_slot_count": pending_natural_slots,
        "materialized_operator_count": len(canonical_fingerprints),
        "fully_materialized": pending_natural_slots == 0 and len(canonical_fingerprints) == 60,
        "legal_class_counts": dict(sorted(legal_counts.items())),
        "manifest_sha256": canonical_sha256(dict(payload)),
    }


def build_dry_plan(payload: Mapping[str, Any]) -> dict[str, Any]:
    validation = validate_selection_manifest(payload)
    entries = list(payload["entries"])
    oracle_by_split_cap: dict[str, int] = {}
    for split in ("dev", "formal"):
        per_cap = sum(
            len(enumerate_legal_configurations(str(item["legal_class"])))
            for item in entries
            if item["split"] == split
        )
        oracle_by_split_cap[split] = per_cap
    formal_matrix_cap_units = 48 * 2
    output = {
        "schema_version": V3_DRY_PLAN_SCHEMA_VERSION,
        "selection_manifest_sha256": validation["manifest_sha256"],
        "matrices": {"dev": 12, "formal": 48, "total": 60},
        "oracle": {
            "dev_per_cap": oracle_by_split_cap["dev"],
            "dev_dual_cap": oracle_by_split_cap["dev"] * 2,
            "formal_per_cap": oracle_by_split_cap["formal"],
            "formal_dual_cap": oracle_by_split_cap["formal"] * 2,
        },
        "operational_llm": {
            "matrix_cap_units": formal_matrix_cap_units,
            "arms": 3,
            "draws": 3,
            "slots": 8,
            "logical_proposals": formal_matrix_cap_units * 3 * 3 * 8,
        },
        "feedback_causal_f2": {
            "matrices": 25,
            "caps": 1,
            "draws": 3,
            "shared_initials": 4,
            "branches": 4,
            "children_per_branch": 4,
            "logical_proposals": 25 * 3 * (4 + 4 * 4),
        },
        "dev_prompt_validation": {"logical_proposals": 12 * 3 * 8},
        "second_backbone": {
            "conditional": True,
            "logical_proposals": 15 * 2 * 3 * 3 * 8,
        },
        "non_llm_actions": {
            "expert": formal_matrix_cap_units,
            "indexed_portfolio": formal_matrix_cap_units * 8,
            "random_without_replacement": formal_matrix_cap_units * 5 * 8,
            "deterministic_feedback_repair": formal_matrix_cap_units * 8,
        },
    }
    output["minimax_logical_proposals"] = (
        output["operational_llm"]["logical_proposals"]
        + output["feedback_causal_f2"]["logical_proposals"]
        + output["dev_prompt_validation"]["logical_proposals"]
    )
    output["dry_plan_sha256"] = canonical_sha256(output)
    return output


def build_materialized_dry_plan(
    selection: Mapping[str, Any], input_index: Mapping[str, Any]
) -> dict[str, Any]:
    output = build_dry_plan(selection)
    records = input_index.get("records")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise V3DesignError("materialized input index records must be an array")
    expected_ids = {str(entry["opaque_id"]) for entry in selection["entries"]}
    observed_ids = {str(record.get("opaque_id")) for record in records}
    if expected_ids != observed_ids or len(records) != len(expected_ids):
        raise V3DesignError("materialized input index coverage does not match selection")
    exact: dict[str, int] = {}
    for split in ("dev", "formal"):
        exact[split] = sum(
            int(record["legal_grid_cell_count"])
            for record in records
            if record.get("split") == split
        )
    upper = dict(output["oracle"])
    output["oracle"] = {
        "dev_per_cap": exact["dev"],
        "dev_dual_cap": 2 * exact["dev"],
        "formal_per_cap": exact["formal"],
        "formal_dual_cap": 2 * exact["formal"],
        "availability_reduction_from_max_per_cap": (
            upper["formal_per_cap"] - exact["formal"]
        ),
    }
    output["input_index_sha256"] = str(input_index.get("index_sha256") or "")
    if len(output["input_index_sha256"]) != 64:
        raise V3DesignError("materialized input index has no frozen index_sha256")
    output.pop("dry_plan_sha256", None)
    output["dry_plan_sha256"] = canonical_sha256(output)
    return output


def validate_supersession_registry(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != V3_REGISTRY_SCHEMA_VERSION:
        raise V3DesignError("unexpected v3 supersession registry schema")
    active = str(payload.get("active_campaign") or "")
    entries = payload.get("entries")
    if not active or not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise V3DesignError("supersession registry requires active_campaign and entries")
    by_name: dict[str, dict[str, Any]] = {}
    for raw in entries:
        if not isinstance(raw, Mapping):
            raise V3DesignError("supersession entry must be an object")
        name = str(raw.get("name") or "")
        status = str(raw.get("status") or "")
        if not name or name in by_name:
            raise V3DesignError("supersession names must be unique and non-empty")
        if status not in {"active", "superseded_for_execution_by_v3"}:
            raise V3DesignError(f"invalid supersession status for {name}")
        by_name[name] = dict(raw)
    if active not in by_name or by_name[active].get("status") != "active":
        raise V3DesignError("active_campaign must name the sole active entry")
    if sum(item.get("status") == "active" for item in by_name.values()) != 1:
        raise V3DesignError("supersession registry must contain exactly one active entry")
    return {"active_campaign": active, "entries": by_name}


def assert_campaign_not_superseded(name: str, registry_path: Path) -> None:
    registry = validate_supersession_registry(
        json.loads(registry_path.read_text(encoding="utf-8"))
    )
    entry = registry["entries"].get(name)
    if entry and entry.get("status") == "superseded_for_execution_by_v3":
        raise V3DesignError(
            f"campaign {name!r} is superseded for execution by "
            f"{registry['active_campaign']!r}"
        )
