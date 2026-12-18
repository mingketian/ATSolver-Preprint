"""Real, budget-charged SMAC ask/tell controls for new rebuttal experiments.

The optional optimizer is imported only on the first proposal, inside the
worker. No target function or numerical execution is hidden in this adapter.
The parameter domain is explicitly *restricted*, not the full native grammar.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import time
import traceback
import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from agentic_linear_solver.hypre_native_backend import normalize_configuration
from agentic_solver.formal_protocol.manifest import canonical_sha256, formal_proposal_sha256
from agentic_solver.formal_protocol.proposer import parse_formal_proposal
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal, FormalProposalResult, PublicWorkloadCard,
)


class SMACProtocolError(RuntimeError):
    """Missing evidence or optimizer failure; never a fabricated numerical failure."""


# Bounds are experimental choices, not claims about the backend's full domain.
# Tuple: kind, lower, upper, default, logarithmic sampling.
_FIELDS = {
    "solver.max_iter": ("int", 100, 2000, 1000, True),
    "solver.krylov_dim": ("int", 10, 100, 30, False),
    "preconditioner.amg.strong_threshold": ("float", 0.05, 0.9, 0.25, False),
    "preconditioner.amg.trunc_factor": ("float", 0.0, 0.3, 0.0, False),
    "preconditioner.amg.p_max": ("int", 0, 8, 4, False),
    "preconditioner.amg.agg_levels": ("int", 0, 2, 0, False),
    "preconditioner.amg.num_sweeps": ("int", 1, 3, 1, False),
    "preconditioner.amg.max_levels": ("int", 5, 25, 25, False),
    "preconditioner.ilu.fill_level": ("int", 0, 5, 0, False),
    "preconditioner.fsai.max_steps": ("int", 1, 10, 5, False),
    "preconditioner.fsai.max_step_size": ("int", 1, 10, 3, False),
    "preconditioner.fsai.kap_tolerance": ("float", 1e-6, 0.1, 0.001, True),
}
# Native setters accept these fields, but the pinned CPU algorithms do not use
# them: HYPRE 9dc9e18, par_ilu_setup.c case 0 (ILUK), and par_fsai_setup.c
# algo_type 1 (adaptive FSAI). Keep their normalized defaults for BOTH methods;
# searching them would spend slots on hash-distinct but numerically identical
# configurations. No ILUT/static-FSAI branch is added by this experiment.
_FROZEN_INACTIVE_FIELDS = {
    "preconditioner.ilu.max_nnz_row": "ILUT-only; this experiment fixes bj-iluk",
    "preconditioner.ilu.drop_threshold": "ILUT-only; this experiment fixes bj-iluk",
    "preconditioner.fsai.max_nnz_row": "static-FSAI-only; this experiment fixes bj-afsai",
    "preconditioner.fsai.threshold": "static-FSAI-only; this experiment fixes bj-afsai",
}


def _get_path(value: dict[str, Any], path: str) -> Any:
    for key in path.split("."):
        value = value[key]
    return value


def _set_path(value: dict[str, Any], path: str, new: Any) -> None:
    keys = path.split(".")
    for key in keys[:-1]:
        value = value[key]
    value[keys[-1]] = new


def _metadata_json(value: Any) -> Any:
    """SMAC metadata contains NaN/inf defaults; preserve them as labeled strings."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _metadata_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_metadata_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _checked_smac_components(scenario, audit: dict[str, Any]):
    """Keep upstream RF/EI arithmetic, rejecting nonfinite outputs before fallback."""
    import numpy as np
    from smac.acquisition.function.expected_improvement import EI
    from smac.model.random_forest.random_forest import RandomForest

    class CheckedRandomForest(RandomForest):
        def _train(self, X, y):
            if not np.isfinite(self._impute_inactive(X)).all() or not np.isfinite(y).all():
                raise SMACProtocolError("nonfinite imputed surrogate training data")
            result = super()._train(X, y)
            audit["training_rows"].append(int(X.shape[0]))
            return result

        def _predict(self, X, covariance_type="diagonal"):
            mean, variance = super()._predict(X, covariance_type=covariance_type)
            if (variance is None or not np.isfinite(mean).all()
                    or not np.isfinite(variance).all() or (variance < 0).any()):
                raise SMACProtocolError("nonfinite/negative surrogate prediction")
            audit["prediction_batches"] += 1
            return mean, variance

    class CheckedEI(EI):
        def _compute(self, X):
            result = super()._compute(X)
            # AbstractAcquisitionFunction.__call__ otherwise replaces NaN with a
            # sentinel. Check the raw EI first instead of masking such an error.
            if not np.isfinite(result).all() or (result < 0).any():
                raise SMACProtocolError("nonfinite/negative expected improvement")
            audit["acquisition_batches"] += 1
            return result

    # Match HPO facade 2.4.0 defaults, explicitly limiting optimizer RF threads.
    model = CheckedRandomForest(
        configspace=scenario.configspace, instance_features=scenario.instance_features,
        seed=scenario.seed, log_y=True, n_trees=10, ratio_features=1.0,
        min_samples_split=2, min_samples_leaf=1, max_depth=2**20,
        bootstrapping=True, n_jobs=1,
    )
    return model, CheckedEI(xi=0.0, log=True)


def parameter_domain_spec() -> dict[str, Any]:
    """Global bounds; per-workload spec additionally binds legal branches/templates."""
    return {
        "schema": "rebuttal-tunable-shared-space-v2",
        "scope": "restricted_bounded_hypre_parameters_not_full_native_grammar",
        "regime": "S", "objective": "solve_time", "direct": False,
        "fields": {
            key: {"kind": val[0], "lower": val[1], "upper": val[2],
                  "default": val[3], "log": val[4]}
            for key, val in _FIELDS.items()
        },
        "other_configuration_fields": "frozen_to_backend_normalized_defaults",
        "frozen_inactive_fields": dict(_FROZEN_INACTIVE_FIELDS),
        "lifecycle": "zero_initial_guess_build_once_single_rhs_no_recycling",
    }


@dataclass
class SharedParameterDomain:
    """One exact domain used by ConfigSpace, ATSolver's prompt, and trusted gate."""

    templates: dict[str, FormalActionProposal]

    @classmethod
    def from_card(cls, card: PublicWorkloadCard) -> SharedParameterDomain:
        if card.regime != "S" or card.rhs_count != 1:
            raise ValueError("shared tunable domain requires single-RHS regime S")
        if "hypre_native_session" not in card.available_backends:
            raise ValueError("shared tunable domain requires the native HYPRE backend")
        pairs = card.action_capabilities.get("solver_preconditioner_pairs")
        if not isinstance(pairs, list):
            raise ValueError("capability-approved solver/preconditioner pairs are required")
        templates: dict[str, FormalActionProposal] = {}
        for pair in sorted(pairs):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("invalid approved solver/preconditioner pair")
            solver, preconditioner = pair
            if solver == "direct":
                continue
            if solver not in {"pcg", "gmres", "fgmres", "bicgstab"}:
                raise ValueError(f"unsupported declared iterative solver: {solver}")
            configuration = normalize_configuration({
                "solver": {"method": solver, "max_iter": 1000,
                           **({"krylov_dim": 30} if solver in {"gmres", "fgmres"} else {})},
                "preconditioner": {"family": preconditioner,
                                   **({preconditioner: {}} if preconditioner != "none" else {})},
            }, trusted_spd=True)  # Capability gate, not an inferred SPD certificate.
            templates[f"{solver}_{preconditioner}"] = FormalActionProposal.model_validate({
                "kind": "action",
                "action": {"execution_platform": "autopcg_native_v1",
                           "backend": "hypre_native_session", "configuration": configuration},
                "lifecycle": {"initial_guess": "zero", "setup_operation": "build",
                              "rhs_per_setup": 1, "native_rhs_block_size": 1},
            })
        if not templates:
            raise ValueError("no legal iterative branches in shared domain")
        return cls(templates)

    def active_fields(self, branch: str) -> list[str]:
        config = self.templates[branch].action.configuration
        result = []
        for path in _FIELDS:
            try:
                _get_path(config, path)
            except KeyError:
                continue
            result.append(path)
        return result

    def spec(self) -> dict[str, Any]:
        return {
            **parameter_domain_spec(),
            "branches": {
                key: {"template": value.model_dump(mode="json"),
                      "active_fields": self.active_fields(key)}
                for key, value in self.templates.items()
            },
        }

    def configspace(self, seed: int):
        from ConfigSpace import Categorical, ConfigurationSpace, Float, InCondition, Integer

        space = ConfigurationSpace(seed=seed)
        ids = list(self.templates)
        branch = Categorical("branch", ids,
                             default="gmres_none" if "gmres_none" in ids else ids[0])
        space.add(branch)
        for path, (kind, lower, upper, default, log) in _FIELDS.items():
            active = [key for key in ids if path in self.active_fields(key)]
            if not active:
                continue
            factory = Integer if kind == "int" else Float
            hp = factory(path, (lower, upper), default=default, log=log)
            space.add(hp)
            if len(active) != len(ids):
                space.add(InCondition(hp, branch, active))
        return space

    def decode(self, values: Mapping[str, Any]) -> FormalActionProposal:
        branch = values.get("branch")
        if branch not in self.templates:
            raise ValueError("unknown shared-domain branch")
        active = self.active_fields(branch)
        if set(values) != {"branch", *active}:
            raise ValueError("configuration must contain exactly its active domain fields")
        payload = self.templates[branch].model_dump(mode="json")
        for path in active:
            kind, lower, upper, _, _ = _FIELDS[path]
            value = values[path]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"non-numeric domain value: {path}")
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"out-of-bounds domain value: {path}")
            if kind == "int" and (not isinstance(value, int)):
                raise ValueError(f"integer domain value required: {path}")
            _set_path(payload["action"]["configuration"], path, value)
        return FormalActionProposal.model_validate(payload)

    def validate(self, proposal: FormalActionProposal) -> bool:
        """STOP is charged normally; all action fields outside the domain are frozen."""
        if proposal.kind == "stop":
            return True
        try:
            payload = proposal.model_dump(mode="json")
            raw = payload["action"]["configuration"]
            config = normalize_configuration(raw, trusted_spd=True)
            branch = f"{config['solver']['method']}_{config['preconditioner']['family']}"
            if branch not in self.templates:
                return False
            values = {"branch": branch,
                      **{path: _get_path(config, path) for path in self.active_fields(branch)}}
            expected = self.decode(values).model_dump(mode="json")
            # Native parsers permit omission of default-valued parameter fields.
            payload["action"]["configuration"] = config
            return payload == expected
        except (KeyError, TypeError, ValueError):
            return False


@dataclass
class ParameterMessageBuilder:
    domain: SharedParameterDomain

    def __call__(self, card: PublicWorkloadCard):
        from agentic_solver.formal_protocol.rebuttal_feedback import full_objective_messages
        from agentic_solver.providers.schemas import ChatMessage

        if card.incumbent_min_absolute_improvement_sec != 0 or card.incumbent_min_relative_improvement != 0:
            raise ValueError("shared solve-time experiment requires zero incumbent margin")
        messages = full_objective_messages(card, objective="solve_time")
        payload = json.loads(messages[1].content)
        payload["mandatory_shared_parameter_domain"] = self.domain.spec()
        system = messages[0].content + (
            " This run is restricted to mandatory_shared_parameter_domain: choose one listed "
            "branch, tune only its active fields within their exact bounds, and keep every "
            "other configuration and lifecycle field equal to that branch's template. "
            "A proposal outside this domain is rejected and still consumes a slot. "
            "The native tool schema is a syntactic superset, not permission to leave this domain."
        )
        return [ChatMessage(role="system", content=system),
                ChatMessage(role="user", content=json.dumps(payload, sort_keys=True))]


class _SMACProposer:
    def __init__(self, *, budget: int, seed: int, objective: str,
                 trace_path: str | Path, failure_cost_sec: float = 1e6):
        if type(budget) is not int or budget not in {3, 6}:
            raise ValueError("SMAC proposal budget must be 3 or 6")
        if type(seed) is not int or seed < 0:
            raise ValueError("SMAC seed must be a nonnegative integer")
        if objective not in {"solve_time", "deployment"}:
            raise ValueError("unsupported SMAC objective")
        if not math.isfinite(failure_cost_sec) or failure_cost_sec <= 0:
            raise ValueError("failure penalty must be finite and positive")
        self.budget, self.seed, self.objective = budget, seed, objective
        self.trace_path, self.failure_cost_sec = Path(trace_path), failure_cost_sec
        self._optimizer = None
        self._pending = None
        self._issued = 0
        self._seen: set[str] = set()
        self.optimizer_wall_time_sec = 0.0
        self._model_audit = {"training_rows": [], "prediction_batches": 0,
                             "acquisition_batches": 0}

    def _trace(self, event: dict[str, Any]) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")

    def _initialize(self) -> None:
        started = time.monotonic()
        optimizer_output = self.trace_path.parent / (self.trace_path.stem + "_smac")
        if self.trace_path.exists() or optimizer_output.exists():
            raise SMACProtocolError("fresh search refuses existing trace/optimizer state")
        try:
            from smac import HyperparameterOptimizationFacade as HPO, Scenario
            from smac.initial_design.default_design import DefaultInitialDesign
        except ImportError as exc:
            raise SMACProtocolError("compatible optional SMAC dependencies are required") from exc
        for package, expected in (("smac", "2.4.0"), ("ConfigSpace", "1.2.2"),
                                  ("scikit-learn", "1.6.1")):
            if importlib.metadata.version(package) != expected:
                raise SMACProtocolError(f"frozen optimizer requires {package}=={expected}")
        space = self._configspace()
        scenario = Scenario(
            space, deterministic=True, n_trials=self.budget, seed=self.seed,
            n_workers=1, use_default_config=False, crash_cost=self.failure_cost_sec,
            output_directory=optimizer_output,
        )
        model, acquisition = _checked_smac_components(scenario, self._model_audit)
        self._optimizer = HPO(
            scenario, target_function=None,
            model=model, acquisition_function=acquisition,
            initial_design=DefaultInitialDesign(scenario, n_configs=1, max_ratio=1.0),
            intensifier=HPO.get_intensifier(scenario, max_config_calls=1),
            config_selector=HPO.get_config_selector(scenario, retrain_after=1),
            overwrite=False, logging_level=False,
        )
        elapsed = time.monotonic() - started
        self.optimizer_wall_time_sec += elapsed
        self._trace({
            "event": "initialize", "optimizer_wall_time_sec": elapsed,
            "smac_version": importlib.metadata.version("smac"),
            "configspace_version": importlib.metadata.version("ConfigSpace"),
            "sklearn_version": importlib.metadata.version("scikit-learn"),
            "budget": self.budget, "seed": self.seed, "objective": self.objective,
            "failure_cost_sec": self.failure_cost_sec,
            "initial_design": "one_charged_default_configuration",
            "max_config_calls": 1, "retrain_after": 1,
            "optimizer_threads": 1, "nonfinite_model_or_acquisition": "fatal",
            "domain": self._domain_spec(),
            "domain_sha256": canonical_sha256(self._domain_spec()),
            "facade_meta": _metadata_json(self._optimizer.meta),
        })

    def _consume(self, history: list[dict[str, Any]]) -> None:
        if self._pending is None:
            return
        trial, index, action_hash = self._pending
        matches = [entry for entry in history if entry.get("proposal_index") == index]
        if len(matches) != 1:
            raise SMACProtocolError(f"expected exactly one feedback record for charged slot {index}")
        entry = matches[0]
        if entry.get("action_sha256") not in {None, action_hash}:
            raise SMACProtocolError("pending SMAC action and verifier feedback hashes disagree")
        feedback = entry.get("feedback")
        if not isinstance(feedback, dict) or type(feedback.get("accepted")) is not bool:
            raise SMACProtocolError("structured accepted/rejected feedback is required")
        accepted = feedback["accepted"]
        if accepted:
            fields = ("solve_time_sec",) if self.objective == "solve_time" else (
                "preprocess_time_sec", "setup_time_sec", "solve_time_sec")
            values = [feedback.get(key) for key in fields]
            if any(type(value) not in {int, float} or not math.isfinite(value) or value < 0
                   for value in values):
                raise SMACProtocolError("accepted candidate lacks measured objective phases")
            cost = float(sum(values))
            if cost >= self.failure_cost_sec:
                raise SMACProtocolError("accepted objective is not below the frozen failure penalty")
        else:
            if not feedback.get("failure_label") or feedback["failure_label"] == "none":
                raise SMACProtocolError("rejected candidate requires an explicit failure label")
            cost = self.failure_cost_sec
        from smac.runhistory.dataclasses import TrialValue
        from smac.runhistory.enumerations import StatusType

        # SUCCESS means the penalized objective was observed, NOT contract acceptance.
        # Missing phase times on failures are not invented as zero-duration measurements.
        started = time.monotonic()
        self._optimizer.tell(trial, TrialValue(
            cost=cost, status=StatusType.SUCCESS,
            additional_info={"contract_accepted": accepted,
                             "failure_label": feedback.get("failure_label"),
                             "proposal_index": index},
        ), save=True)
        elapsed = time.monotonic() - started
        self.optimizer_wall_time_sec += elapsed
        self._pending = None
        self._trace({"event": "tell", "proposal_index": index,
                     "action_sha256": action_hash, "accepted": accepted,
                     "objective_cost_sec": cost, "feedback": deepcopy(feedback),
                     "optimizer_wall_time_sec": elapsed})

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        self._consume(card.public_history)
        if self._issued >= self.budget:
            raise SMACProtocolError("proposer invoked beyond its frozen proposal budget")
        if self._optimizer is None:
            if card.public_history:
                raise SMACProtocolError("fresh SMAC searches cannot import another search's history")
            self._initialize()
        index = self._issued
        # A finite domain may contain fewer unique configurations than the budget.
        # The remaining slot is STOP, not an uncharged resample or sixth preset.
        if self._space_exhausted():
            self._issued += 1
            self._trace({"event": "charged_stop", "proposal_index": index,
                         "reason": "finite_domain_exhausted"})
            return parse_formal_proposal('{"kind":"stop"}', proposal_origin="deterministic_control")
        started = time.monotonic()
        warning_records: list[dict[str, Any]] = []

        def record_warning(message, category, filename, lineno, file=None, line=None):
            frames = traceback.extract_stack()
            diagnostic_mean = any(
                frame.filename.endswith("smac/acquisition/maximizer/local_search.py")
                and frame.name == "_search" and frame.lineno == 588
                for frame in frames
            )
            warning_records.append({
                "category": category.__name__, "message": str(message),
                "source": filename.split("site-packages/")[-1], "line": lineno,
                "classification": "upstream_debug_timing_empty_mean" if diagnostic_mean
                else "unclassified_runtime_warning",
                "smac_stack": [{"source": frame.filename.split("site-packages/")[-1],
                                "line": frame.lineno, "function": frame.name}
                               for frame in frames if "/smac/" in frame.filename],
            })

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always", RuntimeWarning)
                warnings.showwarning = record_warning
                trial = self._optimizer.ask()
        except StopIteration as exc:
            raise SMACProtocolError("optimizer exhausted before its declared domain/budget") from exc
        except Exception as exc:
            self._trace({"event": "optimizer_error", "proposal_index": index,
                         "error_type": type(exc).__name__, "warnings": warning_records})
            raise
        if any(row["classification"] != "upstream_debug_timing_empty_mean"
               for row in warning_records):
            self._trace({"event": "optimizer_error", "proposal_index": index,
                         "error_type": "unclassified_warning", "warnings": warning_records})
            raise SMACProtocolError("unclassified optimizer warning; inspect the preserved trace")
        elapsed = time.monotonic() - started
        self.optimizer_wall_time_sec += elapsed
        values = dict(trial.config)
        proposal = self._decode(values)
        action_hash = formal_proposal_sha256(proposal)
        duplicate = action_hash in self._seen
        self._seen.add(action_hash)
        self._pending = (trial, index, action_hash)
        self._issued += 1
        self._trace({"event": "ask", "proposal_index": index, "configuration": values,
                     "configuration_origin": trial.config.origin,
                     "action_sha256": action_hash, "duplicate": duplicate,
                     "model_audit": deepcopy(self._model_audit), "warnings": warning_records,
                     "optimizer_wall_time_sec": elapsed})
        return parse_formal_proposal(proposal.model_dump_json(), proposal_origin="deterministic_control")

    def finalize_search(self, public_history: list[dict[str, Any]]) -> None:
        """Tell the last charged trial before runtime wall-clock accounting closes."""
        self._consume(public_history)

    def _space_exhausted(self) -> bool:
        return False


class FinitePresetSMACProposer(_SMACProposer):
    def __init__(self, presets: Mapping[str, FormalActionProposal], *, budget: int = 3,
                 seed: int = 0, objective: str = "deployment", trace_path: str | Path,
                 failure_cost_sec: float = 1e6):
        super().__init__(budget=budget, seed=seed, objective=objective, trace_path=trace_path,
                         failure_cost_sec=failure_cost_sec)
        if not presets or any(value.kind != "action" for value in presets.values()):
            raise ValueError("finite SMAC requires nonempty concrete action presets")
        if len({formal_proposal_sha256(value) for value in presets.values()}) != len(presets):
            raise ValueError("preset aliases must not duplicate the same numerical action")
        self.presets = {key: value.model_copy(deep=True) for key, value in presets.items()}

    def _configspace(self):
        from ConfigSpace import Categorical, ConfigurationSpace

        ids = list(self.presets)
        return ConfigurationSpace(seed=self.seed, space={
            "preset_id": Categorical("preset_id", ids,
                                     default="gmres_none" if "gmres_none" in ids else ids[0])})

    def _domain_spec(self):
        return {"schema": "rebuttal-finite-preset-space-v1", "presets": {
            key: proposal.model_dump(mode="json") for key, proposal in self.presets.items()}}

    def _decode(self, values):
        return self.presets[values["preset_id"]].model_copy(deep=True)

    def _space_exhausted(self):
        return len(self._seen) == len(self.presets)


class ParameterSMACProposer(_SMACProposer):
    def __init__(self, domain: SharedParameterDomain, *, budget: int = 6, seed: int = 0,
                 objective: str = "solve_time", trace_path: str | Path,
                 failure_cost_sec: float = 1e6):
        if objective != "solve_time":
            raise ValueError("single-RHS shared parameter study uses the solve-time objective")
        super().__init__(budget=budget, seed=seed, objective=objective, trace_path=trace_path,
                         failure_cost_sec=failure_cost_sec)
        self.domain = deepcopy(domain)

    def _configspace(self):
        return self.domain.configspace(self.seed)

    def _domain_spec(self):
        return self.domain.spec()

    def _decode(self, values):
        return self.domain.decode(values)


@dataclass
class DomainRestrictedProposer:
    """Reject without repair/resampling; runtime charges the returned malformed slot."""

    delegate: Any
    domain: SharedParameterDomain

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        result = self.delegate.propose(card)
        if result.status == "parsed" and result.proposal is not None:
            if not self.domain.validate(result.proposal):
                return result.model_copy(update={
                    "status": "malformed", "proposal": None,
                    "error_message": "proposal_outside_frozen_shared_parameter_domain",
                })
        return result

    def finalize_search(self, public_history: list[dict[str, Any]]) -> None:
        finalize = getattr(self.delegate, "finalize_search", None)
        if callable(finalize):
            finalize(public_history)


def make_parameter_proposer(method: str, card: PublicWorkloadCard, *, client=None,
                            seed: int = 0, budget: int = 6,
                            trace_path: str | Path) -> DomainRestrictedProposer:
    from agentic_solver.formal_protocol.proposer import ChatFormalProposer

    if budget != 6:
        raise ValueError("shared parameter comparison declares a six-slot horizon")
    domain = SharedParameterDomain.from_card(card)
    if method == "smac_parameters":
        delegate = ParameterSMACProposer(domain, seed=seed, budget=budget, trace_path=trace_path)
    elif method == "atsolver_parameters":
        if client is None:
            raise ValueError("ATSolver parameter arm requires an explicitly configured client")
        delegate = ChatFormalProposer(client=client, message_builder=ParameterMessageBuilder(domain))
    else:
        raise ValueError(f"unknown shared parameter method: {method}")
    return DomainRestrictedProposer(delegate=delegate, domain=domain)
