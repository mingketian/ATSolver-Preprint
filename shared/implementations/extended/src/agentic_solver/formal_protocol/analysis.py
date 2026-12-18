"""Prespecified paired statistics for formal campaign comparisons."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class PairedComparison:
    arm_a: str
    arm_b: str
    unit_count: int
    mean_delta_b_minus_a: float
    median_delta_b_minus_a: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    sign_test_pvalue: float
    wilcoxon_pvalue: float | None
    ties: int
    missing_penalized: int
    missing_pairs_excluded: int
    repetition_pair_count: int
    resampling_block_count: int
    inferential_unit: str
    resampling_unit: str
    nonparametric_test_unit: str


def paired_comparison(
    *,
    arm_a: str,
    arm_b: str,
    values_a: dict[str, float | None],
    values_b: dict[str, float | None],
    failure_penalty: float,
    bootstrap_samples: int,
    seed: int,
    cluster_by_unit: dict[str, str] | None = None,
    workload_by_unit: dict[str, str] | None = None,
    provenance_by_workload: dict[str, str] | None = None,
    missing_policy: Literal["penalize", "drop_pair"] = "penalize",
) -> PairedComparison:
    units = sorted(set(values_a) | set(values_b))
    missing = 0
    excluded = 0
    deltas_by_workload: dict[str, list[float]] = {}
    provenance: dict[str, str] = {}
    for unit in units:
        a = values_a.get(unit)
        b = values_b.get(unit)
        if missing_policy == "drop_pair" and (a is None or b is None):
            excluded += 1
            continue
        if a is None:
            a = failure_penalty
            missing += 1
        if b is None:
            b = failure_penalty
            missing += 1
        workload = workload_by_unit.get(unit, unit) if workload_by_unit else unit
        deltas_by_workload.setdefault(workload, []).append(float(b) - float(a))
        provenance[workload] = (
            provenance_by_workload.get(workload, workload)
            if provenance_by_workload
            else cluster_by_unit.get(unit, workload)
            if cluster_by_unit
            else workload
        )
    workload_means = np.asarray(
        [np.mean(deltas_by_workload[workload]) for workload in sorted(deltas_by_workload)],
        dtype=float,
    )
    low, high = hierarchical_bootstrap_mean_ci(
        deltas_by_workload,
        provenance_by_workload=provenance,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    return PairedComparison(
        arm_a=arm_a,
        arm_b=arm_b,
        unit_count=len(deltas_by_workload),
        mean_delta_b_minus_a=(
            float(np.mean(workload_means)) if len(workload_means) else math.nan
        ),
        median_delta_b_minus_a=(
            float(np.median(workload_means)) if len(workload_means) else math.nan
        ),
        bootstrap_ci_low=low,
        bootstrap_ci_high=high,
        sign_test_pvalue=_two_sided_sign_test(workload_means),
        wilcoxon_pvalue=_wilcoxon(workload_means),
        ties=int(np.sum(workload_means == 0.0)),
        missing_penalized=missing,
        missing_pairs_excluded=excluded,
        repetition_pair_count=sum(len(values) for values in deltas_by_workload.values()),
        resampling_block_count=len(set(provenance.values())),
        inferential_unit="workload",
        resampling_unit="provenance_group->workload->repetition",
        nonparametric_test_unit="workload",
    )


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, (name, pvalue) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * float(pvalue))
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def hierarchical_bootstrap_mean_ci(
    values_by_workload: dict[str, list[float]],
    *,
    provenance_by_workload: dict[str, str],
    bootstrap_samples: int,
    seed: int,
) -> tuple[float, float]:
    if not values_by_workload:
        return math.nan, math.nan
    groups: dict[str, list[str]] = {}
    for workload in sorted(values_by_workload):
        groups.setdefault(provenance_by_workload[workload], []).append(workload)
    labels = sorted(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(max(1, bootstrap_samples)):
        sampled_labels = [labels[rng.randrange(len(labels))] for _ in range(len(labels))]
        sampled_workload_means: list[float] = []
        for label in sampled_labels:
            workloads = groups[label]
            sampled_workloads = [
                workloads[rng.randrange(len(workloads))] for _ in range(len(workloads))
            ]
            for workload in sampled_workloads:
                repetitions = values_by_workload[workload]
                sampled_repetitions = [
                    repetitions[rng.randrange(len(repetitions))]
                    for _ in range(len(repetitions))
                ]
                sampled_workload_means.append(float(np.mean(sampled_repetitions)))
        means.append(float(np.mean(sampled_workload_means)))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _two_sided_sign_test(values: np.ndarray) -> float:
    positive = int(np.sum(values > 0.0))
    negative = int(np.sum(values < 0.0))
    n = positive + negative
    if n == 0:
        return 1.0
    tail = min(positive, negative)
    cumulative = sum(math.comb(n, k) for k in range(tail + 1)) / (2**n)
    return min(1.0, 2.0 * cumulative)


def _wilcoxon(values: np.ndarray) -> float | None:
    nonzero = values[values != 0.0]
    if len(nonzero) == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(nonzero, alternative="two-sided").pvalue)
    except Exception:
        return None
