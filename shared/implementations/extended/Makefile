PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PYTHONPATH := src
FORMAL_CONFIG := configs/formal_protocol
FORMAL_REPORTS := reports
FINAL_NATIVE := $(FORMAL_CONFIG)/final_native_study
PRIMARY := $(FINAL_NATIVE)
FINAL_PAPER_STUDY := study/four_contributions_v3
POPULATION := $(FORMAL_CONFIG)/population_manifest.suitesparse_v3_candidate.json
PRIMARY_POPULATION := $(PRIMARY)/unified_benchmark_450_140_30.population.candidate.json
PILOT_PLAN := $(FINAL_NATIVE)/four_workload_minimax_pilot.candidate.json
SMOKE_PLAN := $(FINAL_NATIVE)/four_workload_numeric_smoke.candidate.json
FORMAL_PLAN := $(PRIMARY)/core_systems/atsolver.candidate.json
RUN_LABEL ?= formal-study
STUDY_SPEC ?= $(FINAL_PAPER_STUDY)/STUDY_SPEC.json
FINAL_DATASET := $(FORMAL_CONFIG)/final_benchmark_dataset_450_140_30.json

.PHONY: install native-fetch native-build test test-monolithic test-formal compile audit-actions audit-benchmark smoke readiness candidate-preflight pilot-preflight formal-preflight live-pilot study-status prepare-study run-study run-complete-study run-automatic-study report-primary report-study report-pdf release-audit paper-release-audit lima-setup lima-formal-smoke lima-shell lima-run-automatic-study

install:
	$(PYTHON) -m pip install -e '.[dev]'

native-fetch:
	bash scripts/fetch_dependencies.sh

native-build: native-fetch
	bash scripts/build_atsolver_native_platform.sh

test:
	PYTHON_BIN=$(PYTHON) bash scripts/run_isolated_tests.sh

test-monolithic:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

test-formal:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q tests/test_formal_protocol.py tests/test_formal_evidence_bundle.py tests/test_suitesparse_selection.py tests/test_suitesparse_subset.py

compile:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m compileall -q src scripts tests tools

release-audit: compile test
	@find scripts lima -type f -name '*.sh' -exec bash -n {} +

paper-release-audit:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/audit_final_paper_release.py \
		--repo-root . --study-root $(FINAL_PAPER_STUDY) \
		$(if $(REPORT_ROOT),--primary-report $(REPORT_ROOT)) \
		$(if $(RESULT_ROOT),--result-root $(RESULT_ROOT)) \
		--output reports/final-paper-release-audit.json

# Local formal environment on macOS without administrator rights (docs/LOCAL_LIMA_FORMAL.md).
lima-setup:
	bash lima/lima_formal.sh create
	bash lima/lima_formal.sh bootstrap

lima-formal-smoke:
	bash lima/lima_formal.sh formal --smoke -- bash lima/guest_formal_smoke.sh /results/formal-smoke

lima-shell:
	bash lima/lima_formal.sh shell

audit-actions:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.audit_formal_action_registry --output $(FORMAL_CONFIG)/action_registry.sentinel_audit.json

audit-benchmark:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.audit_unified_benchmark_dataset \
		--dataset $(FINAL_DATASET) \
		--project-root . \
		--suitesparse-stats data/metadata/suitesparse_ssstats_20231031.csv \
		--output-dir $(FORMAL_REPORTS)/final_native_benchmark_audit

smoke:
	ATSOLVER_NATIVE_RESOURCE_MODE=development \
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.run_formal_campaign \
		--plan $(SMOKE_PLAN) \
		--output-dir outputs/final_native_numeric_smoke \
		--allow-development-draft

readiness:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.audit_formal_protocol_readiness --repo-root . --output-dir $(FORMAL_REPORTS)/formal_protocol_readiness_latest

candidate-preflight: compile test audit-actions audit-benchmark pilot-preflight

pilot-preflight:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.preflight_formal_campaign \
		--repo-root . \
		--plan $(PILOT_PLAN) \
		--population $(PRIMARY_POPULATION) \
		--mode pilot \
		--allow-missing-live-key \
		--output $(FORMAL_REPORTS)/final_native_minimax_pilot.no_key.preflight.json

formal-preflight:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.preflight_formal_campaign \
		--repo-root . \
		--plan $(FORMAL_PLAN) \
		--population $(PRIMARY_POPULATION) \
		--mode formal \
		--output $(FORMAL_REPORTS)/final_native_formal_preflight.json

live-pilot: pilot-preflight
	@test -n "$$MINIMAX_IO_API_KEY" -o -n "$$MINIMAX_API_KEY" || (echo "MiniMax API key is not present in this process" >&2; exit 2)
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.run_formal_campaign \
		--plan $(PILOT_PLAN) \
		--output-dir outputs/final_native_minimax_pilot \
		--allow-development-draft --allow-live-api --resume

study-status:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.run_final_research_study \
		--spec $(STUDY_SPEC) status

prepare-study:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/prepare_finalized_paper_study.py \
		--repo-root .

run-study:
	@test -n "$(RESULT_ROOT)" -a -n "$(REPORT_ROOT)" || (echo "set RESULT_ROOT and REPORT_ROOT" >&2; exit 2)
	bash scripts/run_final_research_study_secure_prompt.sh \
		--spec $(STUDY_SPEC) run-all --output-root $(RESULT_ROOT) --report-dir $(REPORT_ROOT) --resume

run-complete-study:
	@test -n "$(RUN_ROOT)" || (echo "set RUN_ROOT to the formal run directory" >&2; exit 2)
	bash scripts/run_complete_openai_study.sh "$(RUN_ROOT)" "$(APPROVED_BY)"

# Owner-authorized one-command path.  Candidate regeneration, C3 re-probe,
# initial sealing, all three successor seals, execution, resume, and reports
# are automatic.  Scientific integrity checks remain fail-closed.
run-automatic-study:
	@test -n "$(RUN_ROOT)" || (echo "set RUN_ROOT to the formal run directory" >&2; exit 2)
	bash scripts/run_automatic_openai_study.sh "$(RUN_ROOT)" "$(APPROVED_BY)"

lima-run-automatic-study:
	bash lima/run_automatic_openai_study.sh "$(ATSOLVER_LIMA_RESULTS_ROOT)" "$(APPROVED_BY)"

report-primary:
	@test -n "$(RESULT_ROOT)" -a -n "$(REPORT_ROOT)" || (echo "set RESULT_ROOT and REPORT_ROOT" >&2; exit 2)
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.run_final_research_study \
		--spec $(STUDY_SPEC) report-primary --result-root $(RESULT_ROOT) --output-dir $(REPORT_ROOT)

report-study:
	@test -n "$(RESULT_ROOT)" -a -n "$(REPORT_ROOT)" || (echo "set RESULT_ROOT and REPORT_ROOT" >&2; exit 2)
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_solver.cli.run_final_research_study \
		--spec $(STUDY_SPEC) report-study --result-root $(RESULT_ROOT) --output-dir $(REPORT_ROOT)

report-pdf:
	@test -n "$(REPORT_ROOT)" || (echo "set REPORT_ROOT to the report-study output" >&2; exit 2)
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/build_final_results_pdf.py \
		--aggregate-dir $(REPORT_ROOT) \
		--output $(REPORT_ROOT)/ATSOLVER_RESULTS.pdf \
		--temp-dir $(REPORT_ROOT)/_figures \
		--commit $$(git rev-parse --short HEAD) \
		--run-label "$(RUN_LABEL)"
