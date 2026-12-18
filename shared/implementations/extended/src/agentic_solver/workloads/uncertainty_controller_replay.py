"""Replay adaptive repair-budget decisions with uncertainty-aware cost drift."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from pydantic import Field

from agentic_solver.schemas import StrictModel


class UncertaintyControllerReplayStepRow(StrictModel):
    """One replayed adaptive-controller decision using uncertainty-adjusted cost drift."""

    replay_id: str
    scenario_label: str
    repeat_id: int
    step_index: int
    case_id: str
    original_selected_source: str
    replay_selected_source: str
    original_repair_triggered: bool
    replay_repair_triggered: bool
    original_repair_budget: int
    replay_repair_budget: int
    original_search_candidate_count: int
    replay_search_candidate_count: int
    original_profile_drift_score: float | None = None
    replay_profile_drift_score: float | None = None
    profile_scope_distance: float | None = None
    matrix_feature_distance: float | None = None
    original_cost_drift_component: float | None = None
    uncertainty_cost_drift_component: float | None = None
    decision_changed: bool = False
    budget_delta: int = 0
    replay_reason: str


class UncertaintyControllerReplayScenarioRow(StrictModel):
    """Scenario-level summary for uncertainty-aware controller replay."""

    replay_id: str
    scenario_label: str
    source_output_dir: str
    step_count: int
    changed_count: int
    changed_rate: float
    mean_original_repair_budget: float
    mean_replay_repair_budget: float
    mean_budget_delta: float
    reduced_budget_count: int
    increased_budget_count: int
    original_repair_rate: float
    replay_repair_rate: float
    interpretation: str


class UncertaintyControllerReplayArtifacts(StrictModel):
    """Written artifacts for uncertainty-aware controller decision replay."""

    replay_id: str
    output_dir: str
    step_rows_csv: str
    step_rows_json: str
    scenario_rows_csv: str
    scenario_rows_json: str
    report_md: str
    plot_png: str
    plot_svg: str
    manifest_json: str
    step_row_count: int
    scenario_row_count: int
    scenario_labels: list[str] = Field(default_factory=list)


def build_uncertainty_controller_replay(
    *,
    replay_id: str,
    scenario_outputs: dict[str, Path],
    uncertainty_step_rows_path: Path,
    output_dir: Path,
    stale_cost_multiplier: float = 2.0,
) -> UncertaintyControllerReplayArtifacts:
    """Replay adaptive repair-budget decisions with uncertainty-adjusted cost evidence."""
    output_dir.mkdir(parents=True, exist_ok=True)
    uncertainty = _load_uncertainty_components(uncertainty_step_rows_path)
    step_rows: list[UncertaintyControllerReplayStepRow] = []
    for label, path in sorted(scenario_outputs.items()):
        step_rows.extend(
            _scenario_replay_rows(
                replay_id=replay_id,
                scenario_label=label,
                output_dir=path,
                uncertainty_components=uncertainty,
                stale_cost_multiplier=stale_cost_multiplier,
            )
        )
    scenario_rows = [
        _scenario_summary(
            replay_id=replay_id,
            scenario_label=label,
            output_dir=path,
            rows=[row for row in step_rows if row.scenario_label == label],
        )
        for label, path in sorted(scenario_outputs.items())
    ]

    step_rows_csv = output_dir / "uncertainty_controller_replay_step_rows.csv"
    step_rows_json = output_dir / "uncertainty_controller_replay_step_rows.json"
    scenario_rows_csv = output_dir / "uncertainty_controller_replay_scenario_rows.csv"
    scenario_rows_json = output_dir / "uncertainty_controller_replay_scenario_rows.json"
    report_md = output_dir / "uncertainty_controller_replay_report.md"
    plot_png = output_dir / "uncertainty_controller_replay_plot.png"
    plot_svg = output_dir / "uncertainty_controller_replay_plot.svg"
    manifest_json = output_dir / "uncertainty_controller_replay_manifest.json"

    _write_csv(step_rows_csv, [row.model_dump(mode="json") for row in step_rows])
    _write_json(step_rows_json, [row.model_dump(mode="json") for row in step_rows])
    _write_csv(scenario_rows_csv, [row.model_dump(mode="json") for row in scenario_rows])
    _write_json(scenario_rows_json, [row.model_dump(mode="json") for row in scenario_rows])
    report_md.write_text(_report(replay_id, scenario_rows), encoding="utf-8")
    _write_plot(scenario_rows, plot_png, plot_svg)

    artifacts = UncertaintyControllerReplayArtifacts(
        replay_id=replay_id,
        output_dir=str(output_dir),
        step_rows_csv=str(step_rows_csv),
        step_rows_json=str(step_rows_json),
        scenario_rows_csv=str(scenario_rows_csv),
        scenario_rows_json=str(scenario_rows_json),
        report_md=str(report_md),
        plot_png=str(plot_png),
        plot_svg=str(plot_svg),
        manifest_json=str(manifest_json),
        step_row_count=len(step_rows),
        scenario_row_count=len(scenario_rows),
        scenario_labels=[row.scenario_label for row in scenario_rows],
    )
    _write_json(manifest_json, artifacts.model_dump(mode="json"))
    return artifacts


def _scenario_replay_rows(
    *,
    replay_id: str,
    scenario_label: str,
    output_dir: Path,
    uncertainty_components: dict[tuple[str, int, str], float],
    stale_cost_multiplier: float,
) -> list[UncertaintyControllerReplayStepRow]:
    rows: list[UncertaintyControllerReplayStepRow] = []
    for steps_path in sorted(output_dir.glob("repeat_*/sequential_policy_steps.json")):
        repeat_id = _repeat_id(steps_path)
        payload = json.loads(steps_path.read_text(encoding="utf-8"))
        for row in payload:
            if row.get("policy_id") != "adaptive_repair_budget_controller":
                continue
            step_index = int(row["step_index"])
            case_id = str(row["case_id"])
            original_k = int(row.get("repair_attempt_budget") or 0)
            original_candidates = int(row.get("search_candidate_count") or original_k)
            uncertainty_component = uncertainty_components.get(
                (scenario_label, step_index, case_id),
                row.get("profile_cost_drift_component"),
            )
            replay_score = _replay_drift_score(
                row=row,
                uncertainty_component=uncertainty_component,
            )
            replay_reason = _replay_reason(row=row, replay_score=replay_score)
            replay_k = _replay_repair_budget(
                row=row,
                replay_reason=replay_reason,
                replay_score=replay_score,
                stale_cost_multiplier=stale_cost_multiplier,
            )
            replay_candidates = min(original_candidates, replay_k) if replay_k > 0 else 0
            replay_source = _replay_source(row=row, replay_reason=replay_reason, replay_k=replay_k)
            changed = replay_k != original_k
            rows.append(
                UncertaintyControllerReplayStepRow(
                    replay_id=replay_id,
                    scenario_label=scenario_label,
                    repeat_id=repeat_id,
                    step_index=step_index,
                    case_id=case_id,
                    original_selected_source=str(row.get("selected_source") or "unknown"),
                    replay_selected_source=replay_source,
                    original_repair_triggered=bool(row.get("repair_triggered")),
                    replay_repair_triggered=replay_k > 0,
                    original_repair_budget=original_k,
                    replay_repair_budget=replay_k,
                    original_search_candidate_count=original_candidates,
                    replay_search_candidate_count=replay_candidates,
                    original_profile_drift_score=_optional_float(row.get("profile_drift_score")),
                    replay_profile_drift_score=replay_score,
                    profile_scope_distance=_optional_float(row.get("profile_scope_distance")),
                    matrix_feature_distance=_optional_float(row.get("matrix_feature_distance")),
                    original_cost_drift_component=_optional_float(row.get("profile_cost_drift_component")),
                    uncertainty_cost_drift_component=_optional_float(uncertainty_component),
                    decision_changed=changed,
                    budget_delta=replay_k - original_k,
                    replay_reason=replay_reason,
                )
            )
    return rows


def _load_uncertainty_components(path: Path) -> dict[tuple[str, int, str], float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, int, str], float] = {}
    for row in payload:
        value = row.get("uncertainty_adjusted_cost_drift")
        if value is None:
            continue
        out[(str(row["scenario_label"]), int(row["step_index"]), str(row["case_id"]))] = float(value)
    return out


def _replay_drift_score(row: dict, uncertainty_component: float | None) -> float | None:
    original_score = _optional_float(row.get("profile_drift_score"))
    if original_score is None:
        return None
    scope = _optional_float(row.get("profile_scope_distance")) or 0.0
    matrix = _optional_float(row.get("matrix_feature_distance")) or 0.0
    cost = 0.5 * (_optional_float(uncertainty_component) or 0.0)
    return min(1.0, max(scope, matrix, cost))


def _replay_reason(row: dict, replay_score: float | None) -> str:
    source = str(row.get("selected_source") or "")
    original_reason = str(row.get("profile_drift_reason") or "")
    if source.startswith("bootstrap"):
        return "bootstrap"
    if "profile_scope_mismatch" in source:
        return "profile_scope_mismatch"
    if "failed_validation" in source:
        return "same_scope_memory_failed_validation"
    if "cost_regressed" in source:
        if (replay_score or 0.0) < 0.25 and bool(row.get("all_rhs_accepted")):
            return "same_scope_memory_no_repair_needed_after_uncertainty_filter"
        return "same_scope_memory_cost_regressed"
    if "same_scope_profile_drift" in source or original_reason in {"high_profile_drift", "moderate_profile_drift"}:
        if (replay_score or 0.0) >= 0.25:
            return "same_scope_profile_drift"
        return "same_scope_memory_no_repair_needed_after_uncertainty_filter"
    if bool(row.get("repair_triggered")):
        return original_reason or "repair_triggered"
    return "same_scope_memory_no_repair_needed"


def _replay_repair_budget(
    *,
    row: dict,
    replay_reason: str,
    replay_score: float | None,
    stale_cost_multiplier: float,
) -> int:
    del stale_cost_multiplier
    if replay_reason == "bootstrap":
        return 1
    if replay_reason == "profile_scope_mismatch":
        if replay_score is not None:
            if replay_score >= 0.65:
                return 3
            if replay_score >= 0.25:
                return 2
            return 1
        return 3
    if replay_reason in {"same_scope_memory_cost_regressed", "same_scope_memory_failed_validation", "same_scope_profile_drift"}:
        return 2
    if replay_reason == "same_scope_memory_no_repair_needed_after_uncertainty_filter":
        return 0
    if bool(row.get("repair_triggered")):
        return int(row.get("repair_attempt_budget") or 1)
    return 0


def _replay_source(*, row: dict, replay_reason: str, replay_k: int) -> str:
    if replay_k == 0:
        return "uncertainty_aware_same_scope_memory_no_repair_needed"
    if replay_reason == "bootstrap":
        return "bootstrap_uncertainty_aware_repair_budget"
    return f"{replay_reason}_then_uncertainty_aware_k{replay_k}_repair"


def _scenario_summary(
    *,
    replay_id: str,
    scenario_label: str,
    output_dir: Path,
    rows: list[UncertaintyControllerReplayStepRow],
) -> UncertaintyControllerReplayScenarioRow:
    original_ks = [float(row.original_repair_budget) for row in rows]
    replay_ks = [float(row.replay_repair_budget) for row in rows]
    deltas = [float(row.budget_delta) for row in rows]
    changed = sum(1 for row in rows if row.decision_changed)
    reduced = sum(1 for row in rows if row.budget_delta < 0)
    increased = sum(1 for row in rows if row.budget_delta > 0)
    original_repairs = sum(1 for row in rows if row.original_repair_triggered)
    replay_repairs = sum(1 for row in rows if row.replay_repair_triggered)
    return UncertaintyControllerReplayScenarioRow(
        replay_id=replay_id,
        scenario_label=scenario_label,
        source_output_dir=str(output_dir),
        step_count=len(rows),
        changed_count=changed,
        changed_rate=(changed / len(rows)) if rows else 0.0,
        mean_original_repair_budget=_mean_required(original_ks),
        mean_replay_repair_budget=_mean_required(replay_ks),
        mean_budget_delta=_mean_required(deltas),
        reduced_budget_count=reduced,
        increased_budget_count=increased,
        original_repair_rate=(original_repairs / len(rows)) if rows else 0.0,
        replay_repair_rate=(replay_repairs / len(rows)) if rows else 0.0,
        interpretation=_interpret(rows),
    )


def _interpret(rows: list[UncertaintyControllerReplayStepRow]) -> str:
    if not rows:
        return "no adaptive controller decisions were available"
    if not any(row.decision_changed for row in rows):
        return "uncertainty-aware replay agrees with the bounded-log controller on this scenario"
    if any(row.budget_delta < 0 for row in rows) and not any(row.budget_delta > 0 for row in rows):
        return "uncertainty-aware replay reduces repair breadth without adding repair decisions"
    if any(row.budget_delta > 0 for row in rows):
        return "uncertainty-aware replay increases repair breadth on some steps; inspect before enabling"
    return "uncertainty-aware replay changes mixed repair decisions"


def _report(replay_id: str, rows: list[UncertaintyControllerReplayScenarioRow]) -> str:
    lines = [
        f"# V3 Uncertainty-Aware Controller Replay: `{replay_id}`",
        "",
        "This artifact replays adaptive repair-budget decisions with Phase50 uncertainty-adjusted cost drift.",
        "It does not rerun solvers and it does not replace the default controller; it is a decision audit.",
        "",
        "| scenario | steps | changed | original K mean | replay K mean | K delta | original repair rate | replay repair rate | interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{row.scenario_label}` | {row.step_count} | {row.changed_count} | "
            f"{row.mean_original_repair_budget:.6g} | {row.mean_replay_repair_budget:.6g} | "
            f"{row.mean_budget_delta:.6g} | {row.original_repair_rate:.6g} | "
            f"{row.replay_repair_rate:.6g} | {row.interpretation} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If replay agrees with the default controller, Phase50 should remain an audit signal rather than a runtime change.",
            "- If replay reduces K on noisy same-scope steps, it is evidence that uncertainty filtering can prevent over-repair.",
            "- If replay increases K, it must be treated as a risk and validated by real solver execution before enabling.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plot(rows: list[UncertaintyControllerReplayScenarioRow], png_path: Path, svg_path: Path) -> None:
    """Write scenario-level original-vs-replay repair budget plot."""
    import matplotlib.pyplot as plt

    labels = [row.scenario_label for row in rows]
    original = [row.mean_original_repair_budget for row in rows]
    replay = [row.mean_replay_repair_budget for row in rows]
    x_positions = list(range(len(labels)))
    width = 0.32
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar([x - width / 2 for x in x_positions], original, width, label="bounded-log controller", color="#c9a86a")
    ax.bar([x + width / 2 for x in x_positions], replay, width, label="uncertainty-aware replay", color="#2f6f73")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("mean repair budget K")
    ax.set_title("V3 uncertainty-aware controller replay")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)


def _repeat_id(path: Path) -> int:
    for part in path.parts:
        if part.startswith("repeat_"):
            try:
                return int(part.split("_", 1)[1])
            except ValueError:
                return -1
    return -1


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _mean_required(values: list[float]) -> float:
    if not values:
        return 0.0
    return statistics.mean(values)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
