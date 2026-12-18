"""User-facing workload input normalization for the V3 advanced solver graph."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, list_suite
from agentic_solver.schemas import ProblemMetadata, StrictModel
from agentic_solver.workloads.schemas import ExecutionBudget, LinearSolveWorkload, RHSInstance, WorkloadSequenceType


class UserProblemInput(StrictModel):
    """Serializable entry point for benchmark, direct-matrix, and file-backed runs.

    Real solver execution still requires concrete matrix/RHS data. This object
    records how that data is supplied and separates reproducibility identifiers
    from user scientific context and hard constraints.
    """

    input_id: str
    source_type: Literal["benchmark", "direct", "matrix_file", "uri"]
    benchmark_suite: str | None = None
    benchmark_case_id: str | None = None
    matrix_uri: str | None = None
    rhs_uri: str | None = None
    rhs_count: int = 1
    rhs_seeds: list[int] = Field(default_factory=list)
    sequence_type_hint: WorkloadSequenceType | None = None
    natural_language_context: str | None = None
    metadata: ProblemMetadata = Field(default_factory=ProblemMetadata)
    budget: ExecutionBudget = Field(default_factory=ExecutionBudget)

    @model_validator(mode="after")
    def validate_source_fields(self) -> "UserProblemInput":
        """Reject ambiguous or incomplete source descriptions."""
        if self.source_type == "benchmark":
            if not self.benchmark_suite or not self.benchmark_case_id:
                raise ValueError("benchmark input requires benchmark_suite and benchmark_case_id")
        if self.source_type in {"matrix_file", "uri"} and not self.matrix_uri:
            raise ValueError("matrix_file/uri input requires matrix_uri")
        if self.rhs_count < 1:
            raise ValueError("rhs_count must be at least 1")
        return self


class NormalizedUserWorkload(StrictModel):
    """Unified controller input after deterministic source and workload parsing."""

    workload: LinearSolveWorkload
    input_source_type: Literal["benchmark", "direct", "matrix_file", "uri"]
    requires_runtime_matrix_payload: bool
    metadata_conflicts: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def normalize_user_problem_input(problem: UserProblemInput) -> NormalizedUserWorkload:
    """Normalize supported user inputs into one workload representation.

    Benchmark input is a reproducibility source. Direct matrix input and file
    input are first-class API shapes, but the current SciPy/PyAMG benchmark
    runner can only execute them once the caller supplies/materializes the
    concrete matrix and RHS payload.
    """
    case_spec = _lookup_case_spec(problem) if problem.source_type == "benchmark" else None
    sequence_type = _infer_sequence_type(problem)
    rhs_instances = _rhs_instances(problem, sequence_type)
    metadata = _metadata_with_rhs_hint(problem.metadata, sequence_type, len(rhs_instances))
    conflicts = _metadata_conflicts(problem, sequence_type, len(rhs_instances))
    workload = LinearSolveWorkload(
        workload_id=f"wl_{problem.input_id}",
        family=metadata.family or (case_spec.case_id if case_spec is not None else problem.input_id),
        sequence_type=sequence_type,
        case_spec=case_spec,
        matrix_source_type=problem.source_type,
        matrix_uri=problem.matrix_uri,
        rhs_uri=problem.rhs_uri,
        natural_language_context=problem.natural_language_context,
        rhs_instances=rhs_instances,
        metadata=metadata,
        budget=problem.budget,
        description=_description(problem, sequence_type),
    )
    return NormalizedUserWorkload(
        workload=workload,
        input_source_type=problem.source_type,
        requires_runtime_matrix_payload=problem.source_type != "benchmark",
        metadata_conflicts=conflicts,
        notes=_normalization_notes(problem, sequence_type),
    )


def _lookup_case_spec(problem: UserProblemInput) -> BenchmarkCaseSpec:
    """Resolve benchmark suite/case id into a deterministic case spec."""
    for case_spec in list_suite(str(problem.benchmark_suite)):
        if case_spec.case_id == problem.benchmark_case_id:
            return case_spec
    raise ValueError(f"Unknown benchmark case {problem.benchmark_suite}/{problem.benchmark_case_id}")


def _infer_sequence_type(problem: UserProblemInput) -> WorkloadSequenceType:
    """Infer workload type from data shape first, metadata second, hint last."""
    if problem.sequence_type_hint in {"time_stepping", "parameter_sweep"}:
        return problem.sequence_type_hint
    if problem.rhs_count > 1 or len(problem.rhs_seeds) > 1:
        return "multi_rhs"
    if problem.metadata.multiple_rhs is True and problem.rhs_count == 1:
        return "single_rhs"
    return problem.sequence_type_hint or "single_rhs"


def _rhs_instances(problem: UserProblemInput, sequence_type: WorkloadSequenceType) -> list[RHSInstance]:
    """Build deterministic RHS descriptors without inventing RHS values."""
    count = max(problem.rhs_count, len(problem.rhs_seeds), 1)
    seeds = list(problem.rhs_seeds) or list(range(count))
    if len(seeds) < count:
        seeds.extend(range(len(seeds), count))
    role = "sample" if sequence_type == "multi_rhs" else "base"
    if sequence_type == "time_stepping":
        role = "time_step"
    if sequence_type == "parameter_sweep":
        role = "parameter_sample"
    return [
        RHSInstance(rhs_id=f"rhs{index}", seed=int(seed), role="base" if index == 0 else role)
        for index, seed in enumerate(seeds[:count])
    ]


def _metadata_with_rhs_hint(
    metadata: ProblemMetadata,
    sequence_type: WorkloadSequenceType,
    rhs_count: int,
) -> ProblemMetadata:
    """Set conservative metadata hints derived from the actual input shape."""
    if metadata.multiple_rhs is not None:
        return metadata
    return metadata.model_copy(update={"multiple_rhs": sequence_type == "multi_rhs" or rhs_count > 1})


def _metadata_conflicts(
    problem: UserProblemInput,
    sequence_type: WorkloadSequenceType,
    rhs_count: int,
) -> list[str]:
    """Report natural-language/metadata claims that conflict with data shape."""
    conflicts: list[str] = []
    if problem.metadata.multiple_rhs is True and rhs_count == 1 and sequence_type == "single_rhs":
        conflicts.append("metadata_claims_multiple_rhs_but_only_one_rhs_was_supplied")
    if problem.metadata.multiple_rhs is False and rhs_count > 1:
        conflicts.append("metadata_claims_single_rhs_but_multiple_rhs_were_supplied")
    return conflicts


def _description(problem: UserProblemInput, sequence_type: WorkloadSequenceType) -> str:
    """Build a concise controller-facing workload description."""
    if problem.source_type == "benchmark":
        return f"Benchmark-backed {sequence_type} workload from {problem.benchmark_suite}/{problem.benchmark_case_id}."
    return f"{problem.source_type}-backed {sequence_type} workload; concrete matrix/RHS must be provided to runtime."


def _normalization_notes(problem: UserProblemInput, sequence_type: WorkloadSequenceType) -> list[str]:
    """Attach audit notes explaining what was inferred deterministically."""
    notes = [f"sequence_type={sequence_type}_inferred_from_data_shape_and_metadata"]
    if problem.natural_language_context:
        notes.append("natural_language_context_used_only_as_metadata_not_as_matrix_source")
    if problem.source_type != "benchmark":
        notes.append("non_benchmark_source_requires_runtime_matrix_payload_before_execution")
    return notes
