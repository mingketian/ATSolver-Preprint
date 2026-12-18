"""Parameter frontier experiments for V3 cost-aware solver policies."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.schemas import SolverActionSpec, SolverPolicy, StrictModel
from agentic_solver.workloads.cost_aware_search import CostAwareSearchConfig, PolicySearchTrial, run_cost_aware_policy_search

FrontierMode = Literal["ilu", "ilu_k", "amg"]


class ParameterFrontierConfig(StrictModel):
    """Parameter grid controls for one frontier experiment."""

    mode: FrontierMode = "ilu"
    target_tolerance: float = 1e-8
    solvers: list[str] = Field(default_factory=lambda: ["gmres", "fgmres", "lgmres"])
    restarts: list[int] = Field(default_factory=lambda: [20, 50, 100])
    drop_tols: list[float] = Field(default_factory=lambda: [1e-2, 1e-4, 1e-6])
    fill_factors: list[float] = Field(default_factory=lambda: [2.0, 10.0, 20.0])
    permc_specs: list[str] = Field(default_factory=lambda: ["COLAMD", "MMD_AT_PLUS_A"])
    drop_rules: list[str] = Field(default_factory=lambda: ["basic,area"])
    diag_pivot_threshes: list[float | None] = Field(default_factory=lambda: [None])
    relax_values: list[int | None] = Field(default_factory=lambda: [None])
    panel_sizes: list[int | None] = Field(default_factory=lambda: [None])
    level_of_fills: list[int] = Field(default_factory=lambda: [1, 2, 3, 4])
    amg_cycles: list[str] = Field(default_factory=lambda: ["V", "W"])
    amg_max_levels: list[int] = Field(default_factory=lambda: [10, 20])
    amg_max_coarse_values: list[int] = Field(default_factory=lambda: [5, 10])
    amg_strengths: list[str] = Field(default_factory=lambda: ["symmetric", "classical"])
    amg_aggregates: list[str] = Field(default_factory=lambda: ["standard"])
    amg_smooths: list[str] = Field(default_factory=lambda: ["jacobi", "energy"])
    amg_smoothers: list[str] = Field(default_factory=lambda: ["block_gauss_seidel"])
    maxiter: int = 1000


class ParameterFrontierRow(StrictModel):
    """One executed parameterized policy row."""

    experiment_id: str
    case_id: str
    mode: FrontierMode
    action_id: str
    solver: str
    preconditioner: str
    scaling: str = "none"
    restart: int | None = None
    maxiter: int | None = None
    options_json: str = "{}"
    accepted: bool
    status: str
    failure_label: str | None = None
    true_relative_residual: float | None = None
    residual_ratio_to_target: float | None = None
    verified_deployment_time_sec: float | None = None
    setup_time_sec: float | None = None
    solve_time_sec: float | None = None
    verify_time_sec: float | None = None
    memory_estimate_bytes: int | None = None
    factor_nnz: int | None = None
    fill_ratio: float | None = None
    pareto_optimal: bool = False


class ParameterFrontierSummary(StrictModel):
    """Aggregate summary for one parameter frontier experiment."""

    experiment_id: str
    case_id: str
    mode: FrontierMode
    action_count: int
    accepted_count: int
    rejected_count: int
    pareto_count: int
    best_time_action_id: str | None = None
    best_time_sec: float | None = None
    lowest_memory_action_id: str | None = None
    lowest_memory_bytes: int | None = None
    accepted_solver_counts: dict[str, int] = Field(default_factory=dict)
    accepted_preconditioner_counts: dict[str, int] = Field(default_factory=dict)


class ParameterFrontierArtifacts(StrictModel):
    """Paths emitted by a parameter frontier experiment."""

    experiment_id: str
    output_dir: str
    rows_csv: str
    rows_json: str
    summary_json: str
    report_md: str
    time_memory_plot_png: str | None = None


def run_parameter_frontier_for_spec(
    *,
    experiment_id: str,
    case_spec: BenchmarkCaseSpec,
    config: ParameterFrontierConfig | None = None,
    output_dir: Path | None = None,
) -> tuple[list[ParameterFrontierRow], ParameterFrontierSummary, ParameterFrontierArtifacts | None]:
    """Materialize a benchmark case and run a parameter frontier experiment."""
    case = materialize_case(case_spec)
    config = config or ParameterFrontierConfig()
    actions = _generate_actions(config)
    rows: list[ParameterFrontierRow] = []
    for index, action in enumerate(actions):
        policy = SolverPolicy(primary=action, rationale=f"parameter frontier action {index}")
        result, _artifact = run_cost_aware_policy_search(
            search_id=f"{experiment_id}_{case.case_id}_{index:03d}",
            case=case,
            config=CostAwareSearchConfig(
                candidate_budget=1,
                refinement_budget=0,
                target_tolerance=config.target_tolerance,
            ),
            provider_policies=[policy],
            output_dir=None,
        )
        trial = result.trials[0] if result.trials else None
        rows.append(_row_from_trial(experiment_id, case.case_id, config.mode, index, action, trial))
    rows = _mark_pareto(rows)
    summary = _summarize(experiment_id, case.case_id, config.mode, rows)
    artifacts = _write_artifacts(output_dir, rows, summary) if output_dir is not None else None
    return rows, summary, artifacts


def _generate_actions(config: ParameterFrontierConfig) -> list[SolverActionSpec]:
    """Generate typed actions for the requested parameter grid."""
    if config.mode == "amg":
        return _generate_amg_actions(config)
    if config.mode == "ilu_k":
        return _generate_ilu_k_actions(config)
    return _generate_ilu_actions(config)


def _generate_ilu_actions(config: ParameterFrontierConfig) -> list[SolverActionSpec]:
    actions: list[SolverActionSpec] = []
    for solver in config.solvers:
        for drop_tol in config.drop_tols:
            for fill_factor in config.fill_factors:
                for permc_spec in config.permc_specs:
                    for drop_rule in config.drop_rules:
                        for diag_pivot_thresh in config.diag_pivot_threshes:
                            for relax in config.relax_values:
                                for panel_size in config.panel_sizes:
                                    restarts = config.restarts if solver == "gmres" else [None]
                                    for restart in restarts:
                                        options: dict[str, Any] = {
                                            "drop_tol": drop_tol,
                                            "fill_factor": fill_factor,
                                            "permc_spec": permc_spec,
                                            "drop_rule": drop_rule,
                                        }
                                        if diag_pivot_thresh is not None:
                                            options["diag_pivot_thresh"] = diag_pivot_thresh
                                        if relax is not None:
                                            options["relax"] = relax
                                        if panel_size is not None:
                                            options["panel_size"] = panel_size
                                        actions.append(
                                            SolverActionSpec(
                                                solver=solver,
                                                preconditioner="ilu",
                                                restart=restart,
                                                maxiter=config.maxiter,
                                                preconditioner_options=options,
                                            )
                                        )
    return actions


def _generate_ilu_k_actions(config: ParameterFrontierConfig) -> list[SolverActionSpec]:
    actions: list[SolverActionSpec] = []
    for solver in config.solvers:
        restarts = config.restarts if solver == "gmres" else [None]
        for level_of_fill in config.level_of_fills:
            for restart in restarts:
                actions.append(
                    SolverActionSpec(
                        solver=solver,
                        preconditioner="ilu_k",
                        restart=restart,
                        maxiter=config.maxiter,
                        preconditioner_options={"level_of_fill": int(level_of_fill), "permc_spec": "NATURAL"},
                    )
                )
    return actions


def _generate_amg_actions(config: ParameterFrontierConfig) -> list[SolverActionSpec]:
    actions: list[SolverActionSpec] = []
    solvers = config.solvers or ["cg", "gmres", "fgmres"]
    for solver in solvers:
        for cycle in config.amg_cycles:
            for max_levels in config.amg_max_levels:
                for max_coarse in config.amg_max_coarse_values:
                    for strength in config.amg_strengths:
                        for aggregate in config.amg_aggregates:
                            for smooth in config.amg_smooths:
                                for smoother in config.amg_smoothers:
                                    actions.append(
                                        SolverActionSpec(
                                            solver=solver,
                                            preconditioner="pyamg_sa",
                                            restart=50 if solver in {"gmres", "fgmres"} else None,
                                            maxiter=config.maxiter,
                                            preconditioner_options={
                                                "amg_cycle": cycle,
                                                "amg_max_levels": max_levels,
                                                "amg_max_coarse": max_coarse,
                                                "amg_strength": strength,
                                                "amg_aggregate": aggregate,
                                                "amg_smooth": smooth,
                                                "amg_smoother": smoother,
                                            },
                                        )
                                    )
    return actions


def _row_from_trial(
    experiment_id: str,
    case_id: str,
    mode: FrontierMode,
    index: int,
    action: SolverActionSpec,
    trial: PolicySearchTrial | None,
) -> ParameterFrontierRow:
    action_id = f"{mode}_{index:03d}_{action.solver}_{action.preconditioner}"
    if trial is None:
        return ParameterFrontierRow(
            experiment_id=experiment_id,
            case_id=case_id,
            mode=mode,
            action_id=action_id,
            solver=action.solver,
            preconditioner=action.preconditioner,
            scaling=action.scaling,
            restart=action.restart,
            maxiter=action.maxiter,
            options_json=json.dumps(action.preconditioner_options, sort_keys=True),
            accepted=False,
            status="not_executed",
        )
    return ParameterFrontierRow(
        experiment_id=experiment_id,
        case_id=case_id,
        mode=mode,
        action_id=action_id,
        solver=trial.workflow.solver,
        preconditioner=trial.workflow.preconditioner,
        scaling=str(trial.workflow.options.get("scaling", "none")),
        restart=trial.workflow.options.get("restart"),
        maxiter=trial.workflow.max_iterations,
        options_json=json.dumps(trial.workflow.options, sort_keys=True),
        accepted=trial.accepted,
        status=trial.status,
        failure_label=trial.failure_label,
        true_relative_residual=trial.true_relative_residual,
        residual_ratio_to_target=trial.residual_ratio_to_target,
        verified_deployment_time_sec=trial.cost.verified_deployment_time_sec,
        setup_time_sec=trial.cost.setup_time_sec,
        solve_time_sec=trial.cost.solve_time_sec,
        verify_time_sec=trial.cost.verify_time_sec,
        memory_estimate_bytes=trial.cost.memory_estimate_bytes,
        factor_nnz=trial.cost.factor_nnz,
        fill_ratio=trial.cost.fill_ratio,
    )


def _mark_pareto(rows: list[ParameterFrontierRow]) -> list[ParameterFrontierRow]:
    accepted = [row for row in rows if row.accepted and row.verified_deployment_time_sec is not None]
    pareto_ids: set[str] = set()
    for candidate in accepted:
        candidate_time = float(candidate.verified_deployment_time_sec or math.inf)
        candidate_memory = float(candidate.memory_estimate_bytes if candidate.memory_estimate_bytes is not None else 0)
        dominated = False
        for other in accepted:
            if other.action_id == candidate.action_id:
                continue
            other_time = float(other.verified_deployment_time_sec or math.inf)
            other_memory = float(other.memory_estimate_bytes if other.memory_estimate_bytes is not None else 0)
            if other_time <= candidate_time and other_memory <= candidate_memory:
                if other_time < candidate_time or other_memory < candidate_memory:
                    dominated = True
                    break
        if not dominated:
            pareto_ids.add(candidate.action_id)
    return [row.model_copy(update={"pareto_optimal": row.action_id in pareto_ids}) for row in rows]


def _summarize(
    experiment_id: str,
    case_id: str,
    mode: FrontierMode,
    rows: list[ParameterFrontierRow],
) -> ParameterFrontierSummary:
    accepted = [row for row in rows if row.accepted]
    best_time = min(
        (row for row in accepted if row.verified_deployment_time_sec is not None),
        key=lambda row: row.verified_deployment_time_sec,
        default=None,
    )
    lowest_memory = min(
        (row for row in accepted if row.memory_estimate_bytes is not None),
        key=lambda row: row.memory_estimate_bytes,
        default=None,
    )
    return ParameterFrontierSummary(
        experiment_id=experiment_id,
        case_id=case_id,
        mode=mode,
        action_count=len(rows),
        accepted_count=len(accepted),
        rejected_count=len(rows) - len(accepted),
        pareto_count=sum(1 for row in rows if row.pareto_optimal),
        best_time_action_id=best_time.action_id if best_time is not None else None,
        best_time_sec=best_time.verified_deployment_time_sec if best_time is not None else None,
        lowest_memory_action_id=lowest_memory.action_id if lowest_memory is not None else None,
        lowest_memory_bytes=lowest_memory.memory_estimate_bytes if lowest_memory is not None else None,
        accepted_solver_counts=_counts(row.solver for row in accepted),
        accepted_preconditioner_counts=_counts(row.preconditioner for row in accepted),
    )


def _counts(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _write_artifacts(
    output_dir: Path,
    rows: list[ParameterFrontierRow],
    summary: ParameterFrontierSummary,
) -> ParameterFrontierArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_csv = output_dir / "parameter_frontier_rows.csv"
    rows_json = output_dir / "parameter_frontier_rows.json"
    summary_json = output_dir / "parameter_frontier_summary.json"
    report_md = output_dir / "parameter_frontier_report.md"
    plot_png = output_dir / "parameter_frontier_time_memory.png"
    payload = [row.model_dump(mode="json") for row in rows]
    _write_csv(rows_csv, payload)
    rows_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    summary_json.write_text(json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8")
    _write_report(report_md, rows, summary)
    plot_path = _write_plot(plot_png, rows)
    return ParameterFrontierArtifacts(
        experiment_id=summary.experiment_id,
        output_dir=str(output_dir),
        rows_csv=str(rows_csv),
        rows_json=str(rows_json),
        summary_json=str(summary_json),
        report_md=str(report_md),
        time_memory_plot_png=str(plot_path) if plot_path is not None else None,
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_report(path: Path, rows: list[ParameterFrontierRow], summary: ParameterFrontierSummary) -> None:
    lines = [
        f"# V3 Parameter Frontier: `{summary.experiment_id}`",
        "",
        f"- Case: `{summary.case_id}`",
        f"- Mode: `{summary.mode}`",
        f"- Actions: {summary.action_count}",
        f"- Accepted: {summary.accepted_count}",
        f"- Rejected: {summary.rejected_count}",
        f"- Pareto-optimal accepted actions: {summary.pareto_count}",
        f"- Fastest accepted action: `{summary.best_time_action_id}` at {summary.best_time_sec} sec",
        f"- Lowest-memory accepted action: `{summary.lowest_memory_action_id}` at {summary.lowest_memory_bytes} bytes",
        "",
        "## Pareto Frontier",
        "",
        "| action | solver | prec | options | time sec | memory bytes | fill | residual ratio |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in [row for row in rows if row.pareto_optimal]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row.action_id}`",
                    f"`{row.solver}`",
                    f"`{row.preconditioner}`",
                    f"`{row.options_json}`",
                    _fmt(row.verified_deployment_time_sec),
                    str(row.memory_estimate_bytes or ""),
                    _fmt(row.fill_ratio),
                    _fmt(row.residual_ratio_to_target),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This experiment answers the parameter-tuning question directly: each row is a typed action,",
            "executed by the real SciPy/PyAMG backend and accepted only by the deterministic validator.",
            "The Pareto frontier contains actions that are not simultaneously dominated in validated time and memory.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_plot(path: Path, rows: list[ParameterFrontierRow]) -> Path | None:
    accepted = [row for row in rows if row.accepted and row.verified_deployment_time_sec is not None]
    if not accepted:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    regular = [row for row in accepted if not row.pareto_optimal]
    pareto = [row for row in accepted if row.pareto_optimal]
    ax.scatter(
        [row.memory_estimate_bytes or 0 for row in regular],
        [row.verified_deployment_time_sec or 0.0 for row in regular],
        alpha=0.55,
        label="accepted",
        color="#7a8793",
    )
    ax.scatter(
        [row.memory_estimate_bytes or 0 for row in pareto],
        [row.verified_deployment_time_sec or 0.0 for row in pareto],
        alpha=0.9,
        label="pareto",
        color="#b85c38",
    )
    ax.set_title("Parameter frontier: validated time vs memory")
    ax.set_xlabel("memory estimate bytes")
    ax.set_ylabel("verified deployment time sec")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"
