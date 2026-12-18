import json
from pathlib import Path

from atsolver.memory import load_memory_bank
from atsolver.policies import FixedDefaultProposer, policy_budget, policy_options
from atsolver.protocol.manifest import canonical_sha256
from run_baselines import PresetBaselines, multi_rhs_entry
from run_main_table import MainTable, first_acceptance_work
from run_memory import MemoryStudy

ROOT = Path(__file__).resolve().parents[1]


def test_main_table_design():
    experiment = MainTable(ROOT / "configs/experiments/main_table.json")
    assert len(experiment.workloads()) == 35
    tasks = experiment.tasks()
    assert len(tasks) == 35 * 6 * 3
    assert len({experiment.task_id(t) for t in tasks}) == len(tasks)


def test_baseline_design_and_rhs_seeds():
    experiment = PresetBaselines(ROOT / "configs/experiments/baselines_m.json")
    workloads = experiment.workloads()
    assert len(workloads) == 105
    assert len(experiment.tasks()) == 420
    entry = json.loads((ROOT / "configs/populations/research35.json").read_text())[0]
    assert multi_rhs_entry(entry, 8)["rhs_seeds"] == [0, 1, 2, 3, 4, 5, 6, 8]
    assert all(w.contract.proposal_budget == 3 for w in workloads)


def test_memory_design_and_banks():
    study = MemoryStudy(ROOT / "configs/experiments/memory_ind.json")
    assert len(study.tasks()) == 24
    expected = {"bank_m6.json": ("d3e6900f", 3), "bank_m8.json": ("945dbbba", 2)}
    for name, (prefix, count) in expected.items():
        cards = load_memory_bank(json.loads((ROOT / "configs/memory" / name).read_text()))
        assert canonical_sha256(cards).startswith(prefix)
        assert len(cards) == count


def test_policies():
    workload = MainTable(ROOT / "configs/experiments/main_table.json").workloads()[0]
    result = FixedDefaultProposer(workload.contract.model_dump(mode="json")).propose(None)
    configuration = result.proposal.action.configuration
    assert configuration["solver"]["method"] == "gmres" and configuration["solver"]["krylov_dim"] == 30
    assert configuration["preconditioner"]["family"] == "amg"
    assert policy_budget("one_shot", 3) == 1 and policy_budget("atsolver", 3) == 3
    assert policy_options("independent_best_of_n", 3)["independent_candidate_width"] == 3


def test_first_acceptance_work():
    def execution(index, accepted):
        return dict(
            source_proposal_index=index,
            accepted=accepted,
            preprocess_time_sec=1.0,
            setup_time_sec=1.0,
            solve_time_sec=1.0,
            verify_time_sec=1.0,
        )

    result = {
        "run": {
            "executions": [execution(0, False), execution(1, True)],
            "physical_cost": {"analysis_time_sec": 0.5},
        }
    }
    assert first_acceptance_work(result, 180.0) == 8.5
    assert first_acceptance_work(None, 180.0) == 180.0


def test_new_experiment_needs_one_config_and_one_class(tmp_path):
    from atsolver.experiment import Experiment, build_workload, read_json

    class FixedDefaultStudy(Experiment):
        def workloads(self):
            population = read_json(self.path(self.config["population"]))[:2]
            return [build_workload(entry, self.config["contract"], "example") for entry in population]

        def uses_provider(self, arm):
            return False

        def proposer(self, task, inputs, directory):
            return FixedDefaultProposer(task.workload.contract.model_dump(mode="json"))

        def search_options(self, task, inputs):
            return policy_options("fixed_default", 1)

    config = {
        "population": str(ROOT / "configs/populations/research35.json"),
        "contract": {"proposal_budget": 1, "trusted_execution_budget": 1},
        "arms": ["fixed_default"],
        "repetitions": [0, 1],
        "epsilon_b": 1e-15,
        "order_seed": 1,
        "worker_timeout_sec": 120.0,
    }
    path = tmp_path / "example.json"
    path.write_text(json.dumps(config))
    study = FixedDefaultStudy(path)
    assert len(study.tasks()) == 4
    assert all(t.workload.contract.proposal_budget == 1 for t in study.tasks())
