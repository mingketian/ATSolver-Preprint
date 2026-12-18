# Implementation, readiness and source-binding audit

This is source/protocol inspection, not a new numbered efficacy experiment. It supports reproducibility questions without substituting an audit for a completed historical run.

Implementation files, relative to `shared/implementations/extended`:

- `src/agentic_solver/cli/audit_formal_protocol_readiness.py`
- `src/agentic_solver/cli/snapshot_formal_implementation.py`
- `src/agentic_solver/cli/build_formal_freeze_candidates.py`
- `src/agentic_solver/cli/freeze_formal_protocol.py`
- `src/agentic_solver/cli/seal_formal_campaign_plan.py`
- `src/agentic_solver/formal_protocol/campaign_plan.py`
- `src/agentic_solver/formal_protocol/plan_sealing.py`

From the repository root:

```bash
python experiments/implementation_audit/run.py snapshot --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/implementation.json
python experiments/implementation_audit/run.py audit --python /absolute/path/to/venv/bin/python -- --output-dir /absolute/path/to/work/readiness
python experiments/implementation_audit/run.py freeze-protocol --python /absolute/path/to/venv/bin/python --runner-help
python experiments/implementation_audit/run.py seal-plan --python /absolute/path/to/venv/bin/python --runner-help
```

The readiness report can identify absent study-specific calibration, result or approval artifacts beyond those supplied in `reproduction/`. Missing prerequisites must not be converted into a pass. `freeze-protocol` and `seal-plan` require real reviewed input artifacts; neither runs calibration on the user's behalf. Source movement/anonymization changes implementation hashes, so freeze new execution plans on the target host before a new experiment rather than editing old hashes. Keep provider secrets, host-sensitive outputs and generated reports outside the tracked tree.

Historical statistics reconstruction, numerical replay and fresh search are separate capabilities documented at each experiment entry. Audit/test success alone does not establish that an unavailable historical runtime can be reconstructed. No API or numerical run is performed by the two inspection commands above.
