from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from atsolver.config import enable_live_api_for_process, find_project_root, live_provider_authorization
from atsolver.profiling.render import render_views
from atsolver.profiling.matrix_profile import profile_matrix
from atsolver.protocol.fingerprints import numeric_array_fingerprint, sparse_matrix_fingerprint
from atsolver.protocol.knowledge import load_knowledge, retrieve_knowledge
from atsolver.protocol.manifest import canonical_sha256, formal_proposal_sha256
from atsolver.protocol.messages import AuditedFormalChatClient
from atsolver.protocol.projector import project_workload_card
from atsolver.protocol.proposer import ScriptedFormalProposer, project_formal_tool_call
from atsolver.protocol.reporting import atomic_write_json
from atsolver.protocol.retiming import deployment_execution_metrics, selected_private_proposals
from atsolver.protocol.schemas import (
    FormalActionProposal,
    FormalProviderPlan,
    FormalWorkload,
    IsolatedFormalWorkloadResult,
    PublicWorkloadCard,
)
from atsolver.protocol.unified_runtime import materialize_workload_cases
from atsolver.protocol.worker import run_formal_workload_isolated
from atsolver.providers.anthropic_chat import AnthropicChatClient
from atsolver.providers.gemini import GeminiChatClient, ImagePart
from atsolver.providers.openai_chat import OpenAIChatClient

PANELS = ("structure_natural", "structure_rcm", "magnitude_positive", "magnitude_negative")
DEPLOYMENT_PHASES = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def contract_id(prefix: str, contract: dict[str, Any]) -> str:
    return f"{prefix}::" + canonical_sha256({k: v for k, v in contract.items() if k != "contract_id"})


def build_workload(entry: dict[str, Any], overrides: dict[str, Any], prefix: str) -> FormalWorkload:
    data = deepcopy(entry)
    contract = data["contract"]
    contract.update(deepcopy(overrides))
    if "admissible_solvers" not in overrides and not contract.get("allow_direct", True):
        contract["admissible_solvers"] = [s for s in contract["admissible_solvers"] if s != "direct"]
    contract["capability_record"].update(
        available_components=contract["available_backends"],
        backend_versions={},
        environment_fingerprint_sha256=None,
    )
    contract["contract_id"] = contract_id(prefix, contract)
    return FormalWorkload.model_validate(data)


def provider_client(provider: dict[str, Any], images: Iterable[ImagePart] = ()):
    plan = FormalProviderPlan.model_validate(provider)
    common = dict(
        model=plan.model_id,
        temperature=plan.temperature,
        max_output_tokens=plan.max_completion_tokens,
        timeout_sec=plan.timeout_sec,
        retry_policy=plan.retry_policy,
        input_price_per_million_usd=plan.input_price_per_million_usd,
        output_price_per_million_usd=plan.output_price_per_million_usd,
        pricing_source=plan.pricing_source,
        response_tool_call_adapter=project_formal_tool_call,
    )
    cache = dict(
        cache_read_price_per_million_usd=plan.cache_read_price_per_million_usd,
        cache_creation_price_per_million_usd=plan.cache_creation_price_per_million_usd,
    )
    if plan.provider == "openai":
        client = OpenAIChatClient(**common, **cache, reasoning_effort=plan.effort)
    elif plan.provider == "anthropic":
        client = AnthropicChatClient(**common, **cache, effort=plan.effort)
    elif plan.provider == "gemini":
        client = GeminiChatClient(**common, thinking_level=plan.thinking_level)
    else:
        raise ValueError(f"unsupported provider: {plan.provider}")
    images = list(images)
    if images:
        client.attach_images(images, canonical_panel_order=list(PANELS))
    return client


def infrastructure_failed(result: IsolatedFormalWorkloadResult) -> bool:
    if result.result is None or result.worker_error is not None or result.worker_audit.timed_out:
        return True
    if any(
        p.terminal_outcome == "provider_failed" or p.parse_status == "not_received"
        for p in result.result.run.proposals
    ):
        return True
    if any(p.status == "provider_failed" for p in result.result.private_provider_attempts):
        return True
    return any(e.failure_label == "worker_infrastructure_failure" for e in result.result.run.executions)


def replay_action(
    *,
    run_id: str,
    protocol_sha256: str,
    arm: str,
    workload: FormalWorkload,
    proposal: FormalActionProposal,
    epsilon_b: float,
    selection_objective: str,
    worker_timeout_sec: float,
) -> dict[str, Any]:
    sha = formal_proposal_sha256(proposal)
    data = workload.model_dump(mode="json")
    data["contract"].update(proposal_budget=1, trusted_execution_budget=1)
    started = time.perf_counter()
    result = run_formal_workload_isolated(
        run_id=run_id,
        protocol_sha256=protocol_sha256,
        arm_id=arm,
        workload=FormalWorkload.model_validate(data),
        proposer=ScriptedFormalProposer(responses=[proposal.model_dump_json()]),
        epsilon_b=epsilon_b,
        stop_on_first_accepted=True,
        allowed_action_sha256s=(sha,),
        selection_objective=selection_objective,
        worker_timeout_sec=worker_timeout_sec,
    )
    executions = result.result.run.executions if result.result else []
    if any(e.action_sha256 != sha for e in executions):
        raise RuntimeError("replay executed a different action")
    metrics = deployment_execution_metrics(result, executions)
    metrics["deployment_time_sec"] = (
        sum(metrics[k] for k in DEPLOYMENT_PHASES)
        if metrics["accepted"] and all(metrics[k] is not None for k in DEPLOYMENT_PHASES)
        else None
    )
    first = executions[0].model_dump(mode="json") if executions else {}
    extra = {
        key: first.get(key)
        for key in ("iteration_count", "failure_category", "true_relative_residual", "peak_rss_bytes")
        if key not in metrics
    }
    return dict(
        metrics,
        **extra,
        selected_action_sha256=sha,
        replay_wall_time_sec=time.perf_counter() - started,
        infrastructure_error=infrastructure_failed(result),
        replay=result.model_dump(mode="json"),
    )


@dataclass(frozen=True)
class Task:
    workload: FormalWorkload
    repetition: int
    arm: str


@dataclass
class Inputs:
    card: PublicWorkloadCard
    images: list[ImagePart] = field(default_factory=list)
    knowledge: list[dict[str, Any]] = field(default_factory=list)
    render_statistics: dict[str, Any] = field(default_factory=dict)
    audit: dict[str, Any] = field(default_factory=dict)


class Experiment:
    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path).resolve()
        self.config = read_json(self.config_path)
        self.root = find_project_root(self.config_path.parent)
        provider = self.config.get("provider")
        self.provider = read_json(self.path(provider)) if provider else None
        self.protocol_sha256 = canonical_sha256({"config": self.config, "provider": self.provider})

    def path(self, value: str | Path) -> Path:
        value = Path(value)
        return value if value.is_absolute() else (self.root / value).resolve()

    def workloads(self) -> list[FormalWorkload]:
        raise NotImplementedError

    def arms(self) -> list[str]:
        return list(self.config["arms"])

    def repetitions(self) -> list[int]:
        return list(self.config.get("repetitions", [0]))

    def uses_provider(self, arm: str) -> bool:
        return True

    def task_id(self, task: Task) -> str:
        return f"{canonical_sha256(task.workload.workload_id)[:16]}-r{task.repetition}-{task.arm}"

    def tasks(self) -> list[Task]:
        seed = self.config["order_seed"]
        workloads = sorted(self.workloads(), key=lambda w: canonical_sha256([seed, w.workload_id]))
        return [
            Task(workload, rep, arm)
            for rep in self.repetitions()
            for workload in workloads
            for arm in sorted(
                self.arms(), key=lambda a: canonical_sha256([seed, rep, workload.workload_id, a])
            )
        ]

    def prepare(self, task: Task, *, evidence: bool) -> Inputs:
        workload = task.workload
        cases = materialize_workload_cases(workload)
        profiles = [profile_matrix(case) for case in cases]
        card = project_workload_card(
            profile=profiles[0],
            constraint_profiles=profiles,
            constraint_metadata=[case.metadata for case in cases],
            contract=workload.contract,
            remaining_proposals=workload.contract.proposal_budget,
            remaining_executions=workload.contract.trusted_execution_budget,
        )
        audit = {
            "matrix_sha256": sparse_matrix_fingerprint(cases[0].A),
            "rhs_sha256s": [numeric_array_fingerprint(case.b, domain="rhs") for case in cases],
            "public_card_sha256": canonical_sha256(card.model_dump(mode="json")),
        }
        inputs = Inputs(card=card, audit=audit)
        if evidence:
            knowledge_path = self.config.get("knowledge")
            if knowledge_path:
                inputs.knowledge, retrieval = retrieve_knowledge(
                    payload=load_knowledge(self.path(knowledge_path)),
                    query=card.model_dump(mode="json"),
                    limit=self.config.get("knowledge_limit", 3),
                )
                audit["knowledge_retrieval"] = retrieval
            renderer = self.config.get("renderer")
            if renderer:
                views = render_views(cases[0].A, **renderer)
                inputs.images = [
                    ImagePart(panel_id=name, png_bytes=blob)
                    for name, blob in zip(
                        PANELS,
                        (
                            views.structure_png,
                            views.structure_rcm_png,
                            views.positive_png,
                            views.negative_png,
                        ),
                    )
                ]
                inputs.render_statistics = dict(views.stats)
                audit["images"] = {image.panel_id: image.sha256 for image in inputs.images}
        return inputs

    def client(self, inputs: Inputs, directory: Path):
        if self.provider is None:
            raise ValueError("this experiment has no provider configuration")
        return AuditedFormalChatClient(
            provider_client(self.provider, inputs.images), directory / "provider_audit.jsonl"
        )

    def proposer(self, task: Task, inputs: Inputs, directory: Path):
        raise NotImplementedError

    def search_options(self, task: Task, inputs: Inputs) -> dict[str, Any]:
        return {}

    def execution_workload(self, task: Task) -> FormalWorkload:
        return task.workload

    def worker_timeout_sec(self) -> float:
        return float(self.config["worker_timeout_sec"])

    def selection_objective(self) -> str:
        return self.config.get("selection_objective", "deployment_time")

    def _bind_output(self, output: Path) -> None:
        manifest = {"config": self.config, "provider": self.provider, "protocol_sha256": self.protocol_sha256}
        path = output / "experiment.json"
        if path.exists():
            if read_json(path) != manifest:
                raise ValueError(f"{output} belongs to a different experiment configuration")
        else:
            output.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, manifest)

    def select(self, arms: list[str] | None = None, limit: int | None = None) -> list[Task]:
        tasks = [t for t in self.tasks() if arms is None or t.arm in arms]
        return tasks if limit is None else tasks[:limit]

    def run_searches(
        self,
        output: str | Path,
        *,
        allow_live_api: bool = False,
        arms: list[str] | None = None,
        limit: int | None = None,
    ) -> None:
        output = Path(output)
        self._bind_output(output)
        for task in self.select(arms, limit):
            directory = output / "tasks" / self.task_id(task)
            if (directory / "search.json").exists():
                continue
            live = self.uses_provider(task.arm)
            if live:
                if not allow_live_api:
                    raise ValueError(f"arm {task.arm} calls a model; pass --allow-live-api")
                enable_live_api_for_process()
                authorization = live_provider_authorization(self.provider["provider"])
                if not authorization.authorized:
                    raise ValueError(authorization.skip_message)
            directory.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            inputs = self.prepare(task, evidence=live)
            proposer = self.proposer(task, inputs, directory)
            preparation = time.perf_counter() - started
            result = run_formal_workload_isolated(
                run_id=self.task_id(task),
                protocol_sha256=self.protocol_sha256,
                arm_id=task.arm,
                workload=self.execution_workload(task),
                proposer=proposer,
                epsilon_b=self.config["epsilon_b"],
                worker_timeout_sec=self.worker_timeout_sec(),
                **self.search_options(task, inputs),
            )
            row = {
                "workload_id": task.workload.workload_id,
                "repetition": task.repetition,
                "arm": task.arm,
                "status": "infrastructure_error" if infrastructure_failed(result) else "completed",
                "satisfied": bool(result.result and result.result.satisfied),
                "selected_action_sha256": result.result.accepted_action_sha256 if result.result else None,
                "input_audit": inputs.audit,
                "input_preparation_time_sec": preparation,
                "search_wall_time_sec": time.perf_counter() - started,
                "search": result.model_dump(mode="json"),
            }
            atomic_write_json(directory / "search.json", row)
            print(
                json.dumps({k: row[k] for k in ("workload_id", "repetition", "arm", "status", "satisfied")}),
                flush=True,
            )
            if row["status"] != "completed":
                raise RuntimeError(
                    f"infrastructure failure recorded for {self.task_id(task)}; inspect before rerunning"
                )

    def run_replays(
        self,
        output: str | Path,
        *,
        arms: list[str] | None = None,
        limit: int | None = None,
    ) -> None:
        output = Path(output)
        self._bind_output(output)
        replay = self.config.get("replay", {"warmups": 1, "measured": 5})
        tasks = self.select(arms, limit)
        for index in range(replay["warmups"] + replay["measured"]):
            for task in tasks:
                directory = output / "tasks" / self.task_id(task)
                row = read_json(directory / "search.json")
                if not row["satisfied"]:
                    continue
                path = directory / f"replay-{index}.json"
                if path.exists():
                    continue
                search = IsolatedFormalWorkloadResult.model_validate(row["search"])
                selected = selected_private_proposals(search.result, mode="selected_incumbent")
                if len(selected) != 1 or selected[0].proposal_sha256 != row["selected_action_sha256"]:
                    raise ValueError(f"selected configuration of {self.task_id(task)} is not unique")
                record = replay_action(
                    run_id=f"replay-{self.task_id(task)}-{index}",
                    protocol_sha256=self.protocol_sha256,
                    arm=task.arm,
                    workload=task.workload,
                    proposal=selected[0].proposal,
                    epsilon_b=self.config["epsilon_b"],
                    selection_objective=self.selection_objective(),
                    worker_timeout_sec=self.worker_timeout_sec(),
                )
                record.update(
                    workload_id=task.workload.workload_id,
                    repetition=task.repetition,
                    arm=task.arm,
                    repeat_index=index,
                    warmup=index < replay["warmups"],
                )
                atomic_write_json(path, record)
                print(
                    json.dumps(
                        {
                            "task": self.task_id(task),
                            "repeat": index,
                            "accepted": record["accepted"],
                            "deployment_time_sec": record["deployment_time_sec"],
                        }
                    ),
                    flush=True,
                )

    def load_records(self, output: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        output = Path(output)
        searches = [read_json(p) for p in sorted(output.glob("tasks/*/search.json"))]
        replays = [read_json(p) for p in sorted(output.glob("tasks/*/replay-*.json"))]
        return searches, replays

    def summarize(self, output: str | Path) -> dict[str, Any]:
        raise NotImplementedError
