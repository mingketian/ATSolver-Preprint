"""Real formal loop with fake provider/worker only: no API or solver runs."""
from copy import deepcopy
import json
import pickle

import pytest

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.cli import run_rebuttal_generalization as cli
from agentic_solver.formal_protocol import unified_runtime as runtime
from agentic_solver.formal_protocol.native_protocol import native_fixed_default_action
from agentic_solver.formal_protocol.proposer import ChatFormalProposer
from agentic_solver.formal_protocol.rebuttal_feedback import make_rebuttal_proposer
from agentic_solver.formal_protocol.rebuttal_generalization_retrieval import select_experience
from agentic_solver.formal_protocol.rebuttal_smac import DomainRestrictedProposer, SharedParameterDomain
from agentic_solver.formal_protocol.schemas import FormalWorkload, SequentialATSolverProtocol
from test_rebuttal_feedback import _card, _contract, _completion
from test_rebuttal_matched_runtime import native_m_loop


class RecordingClient:
    """Pickleable mock provider; each legal proposal has a distinct max_iter."""
    def __init__(self, proposal):
        self.proposal = proposal.model_dump(mode="json")
        self.requests = []

    def create_chat_completion_with_tools(self, messages, *, response_tools):
        self.requests.append((deepcopy(messages), deepcopy(response_tools)))
        payload = deepcopy(self.proposal)
        payload["action"]["configuration"]["solver"]["max_iter"] = 1000 + len(self.requests)
        return _completion().model_copy(update={"content": json.dumps(payload)})


def _workload():
    return FormalWorkload(workload_id="offline-task7", contract=_contract(),
        case_specs=[BenchmarkCaseSpec(case_id="offline-task7", generator="diagonal_dominant", params={"n": 8, "seed": 3})],
        rhs_seeds=[0])


def _run(workload, proposer, context, *, full):
    return runtime.run_formal_workload(run_id="offline-task7", protocol_sha256="c" * 64,
        arm_id="offline-task7", workload=workload, proposer=proposer, epsilon_b=1e-15,
        retrieved_experience=context, history_visibility="structured", stop_on_first_accepted=False,
        selection_objective="solve_time", fixed_proposal_horizon=True, stop_policy="trusted_admissibility",
        sequential_atsolver_protocol=SequentialATSolverProtocol() if full else None)


def test_both_retrieval_arms_execute_six_step_runtime_with_complete_v3_context(native_m_loop):
    _, sessions = native_m_loop  # Installs the offline numerical-worker substitute.
    knowledge = [{"title": "fixed public guidance", "content": "Check the original-system residual."}]
    experience, audit = select_experience(_card(), target_families={"new/source"})
    assert len(experience) == 3 and audit["shown_execution_rows"] == 18
    payloads = []
    for context in (knowledge, knowledge + experience):
        workload = _workload()
        client = RecordingClient(native_fixed_default_action(workload.contract))
        proposer = make_rebuttal_proposer(client, "atsolver_full")
        result = _run(workload, proposer, context, full=True)
        assert result.satisfied and len(result.run.proposals) == len(result.run.executions) == 6
        assert len(client.requests) == 6
        messages = [json.loads(request[0][1].content) for request in client.requests]
        payloads.append(messages)
        serialized = [json.dumps(payload) for payload in messages]
        if len(context) > 1:
            assert all("atsolver.task7-execution-table.v1" in text for text in serialized)
            assert all('"shown_execution_count": 6' in text for text in serialized)
            assert all(not any(card_id in text for card_id in audit["selected_card_ids"]) for text in serialized)
        else:
            assert all("atsolver.task7-execution-table.v1" not in text for text in serialized)
    assert len(sessions) == 12 and all(session.closed for session in sessions)
    assert payloads[0][0]["budget"] == payloads[1][0]["budget"]


def test_tried_list_domain_proposer_survives_pickle_then_runs_real_loop(native_m_loop):
    _, sessions = native_m_loop
    workload = _workload()
    card = cli.matched.prepare_input({"study_kind": "s-parameters", "horizon": 6}, workload, evidence=False)[0]
    domain = SharedParameterDomain.from_card(card)
    client = RecordingClient(domain.templates["gmres_none"])
    proposer = DomainRestrictedProposer(ChatFormalProposer(client=client,
                        message_builder=cli.TriedListParameterBuilder(domain)), domain)
    restored = pickle.loads(pickle.dumps(proposer))
    result = _run(workload, restored, [], full=False)
    assert result.satisfied and len(result.run.proposals) == len(result.run.executions) == 6
    assert len(sessions) == 6 and all(session.closed for session in sessions)
    for card in result.public_cards:
        messages = cli.TriedListParameterBuilder(domain)(card)
        payload = json.loads(messages[1].content)
        assert payload["mandatory_shared_parameter_domain"] == domain.spec()
        assert all(set(row) == {"action", "lifecycle"} for row in payload["history"])
