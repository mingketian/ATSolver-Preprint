"""Real rendering -> production factory -> intercepted HTTP, with no API spend."""
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import pytest
import scipy.sparse as sp
from PIL import Image

from agentic_solver.cli import run_formal_campaign as runner
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.providers.gemini import ImagePart
from agentic_solver.providers.schemas import ChatMessage


@pytest.fixture
def plan():
    return load_campaign_plan(Path(__file__).resolve().parents[1] /
        "study/four_contributions_v3/plans/c2_multimodal_channels.candidate.json",
        require_frozen=False)


@pytest.fixture
def assets(plan, monkeypatch):
    # Asymmetric, signed matrix exercises all four real renderer outputs.
    matrix = sp.csr_matrix([[4., -1., 0.], [2., 5., -3.], [0., 1., 6.]])
    monkeypatch.setattr(runner, "materialize_case", lambda _: SimpleNamespace(A=matrix))
    return runner._c2_render_assets(plan, plan.workloads[0].workload)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_runtime_recognizes_both_c2_versions(plan, version):
    plan.evaluation_panel["comparison_protocol"] = f"c2_multimodal_channels_{version}"
    assert runner._is_c2_plan(plan)


def test_unknown_revision_cannot_silently_skip_rendering(plan):
    plan.evaluation_panel["comparison_protocol"] = "c2_multimodal_channels_v999"
    with pytest.raises(ValueError, match="Unsupported C2"):
        runner._is_c2_plan(plan)


def test_missing_assets_fail_before_key_lookup(plan, monkeypatch):
    monkeypatch.setitem(runner.PROVIDER_KEY_READERS, "openai",
                        lambda: pytest.fail("must fail before reading any key"))
    with pytest.raises(ValueError, match="missing or incomplete"):
        runner._proposer_factory(plan, seed=0)


@pytest.mark.parametrize("fault", ["empty_D", "absent_E", "wrong_order", "bad_png", "different_bytes", "bad_plan"])
def test_invalid_intervention_fails_closed(plan, assets, fault):
    _, by_arm, _ = assets
    if fault == "empty_D":
        by_arm["channel_D"] = []
    elif fault == "absent_E":
        del by_arm["channel_E"]
    elif fault == "wrong_order":
        by_arm["channel_G"].reverse()
    elif fault == "bad_png":
        by_arm["channel_D"][0] = ImagePart("structure_natural", b"\x89PNG\r\n\x1a\ninvalid")
    elif fault == "different_bytes":
        buf = BytesIO()
        Image.new("L", (512,512), 42).save(buf, format="PNG")
        by_arm["channel_D"][0] = ImagePart("structure_natural", buf.getvalue())
    else:
        plan.evaluation_panel["channels"]["E"] = []
    with pytest.raises((ValueError, OSError)):
        runner._validate_c2_images(plan, by_arm)


def test_render_factory_http_and_trace_agree(plan, assets, monkeypatch, tmp_path):
    _, by_arm, elapsed = assets
    monkeypatch.setenv("AGENTIC_SOLVER_ALLOW_LIVE_API", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-only")
    monkeypatch.setenv("AGENTIC_SOLVER_PROVIDER_AUDIT_LOG", str(tmp_path/"calls.jsonl"))
    captured = []
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "content": "{}"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}).encode()
    def urlopen(request, *, timeout):
        captured.append(json.loads(request.data))
        return Response()
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    factory = runner._proposer_factory(plan, seed=0, image_parts_by_arm=by_arm,
                                      render_time_sec=elapsed)
    texts = []
    for channel, count in zip("CDEG", [0, 2, 2, 4]):
        client = factory(f"channel_{channel}").client
        result = client.create_chat_completion([ChatMessage(role="user", content="same numeric card")])
        content = captured[-1]["messages"][-1]["content"]
        images = [p for p in content if p["type"] == "image_url"]
        texts.append([p for p in content if p["type"] == "text"])
        assert len(images) == count == result.trace.image_panel_count
        hashes = []
        for image, expected in zip(images, by_arm[f"channel_{channel}"]):
            data = base64.b64decode(image["image_url"]["url"].split(",",1)[1], validate=True)
            assert data == expected.png_bytes
            with Image.open(BytesIO(data)) as png:
                assert png.size == (512, 512)
                png.verify()
            hashes.append(hashlib.sha256(data).hexdigest())
        assert (result.trace.image_panel_sha256s or "") == ",".join(hashes)
    assert all(t == texts[0] for t in texts)
    assert len(captured) == 4
    with pytest.raises(ValueError, match="undeclared arm"):
        factory("channel_typo")
    with pytest.raises(ValueError, match="requires a user message"):
        factory("channel_G").client._messages([ChatMessage(role="system", content="only system")])
    runner._write_c2_image_audit(tmp_path, by_arm, elapsed)
    manifest = json.loads((tmp_path/"c2_images/manifest.json").read_text())
    assert [len(manifest["channels"][f"channel_{c}"]) for c in "CDEG"] == [0,2,2,4]
    for p in by_arm["channel_G"]:
        assert (tmp_path/"c2_images"/f"{p.panel_id}.png").read_bytes() == p.png_bytes


def test_v2_cli_reaches_campaign_with_real_images(plan, assets, monkeypatch, tmp_path):
    """Catches the original v1-only dispatch bug, not just helper correctness."""
    plan = plan.model_copy(update={"workloads": plan.workloads[:1], "seeds": [0]})
    monkeypatch.setattr(runner, "load_campaign_plan", lambda *a, **k: plan)
    monkeypatch.setattr(runner, "current_implementation_snapshot",
                        lambda: {"snapshot_sha256": plan.protocol_sha256})
    monkeypatch.setattr(runner, "_load_bound_f2_placebo_bank", lambda **k: None)
    monkeypatch.setattr(runner, "_load_bound_rq3_m_control_bundle", lambda **k: None)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-only")
    monkeypatch.setenv("AGENTIC_SOLVER_ALLOW_LIVE_API", "1")
    # Restore environment even though the sentinel intentionally stops the CLI.
    monkeypatch.setenv("AGENTIC_SOLVER_PROVIDER_AUDIT_LOG", "")
    monkeypatch.setenv("AGENTIC_SOLVER_RUNTIME_AUDIT_LOG", "")
    class ReachedCampaign(Exception):
        pass
    def campaign(**kwargs):
        assert kwargs["matrix_render_statistics"]
        for c, expected in zip("CDEG", [0,2,2,4]):
            client = kwargs["proposer_factory"](f"channel_{c}").client
            payload = client._request_payload(
                [ChatMessage(role="user", content="same card")], response_tools=[])
            assert sum(p["type"] == "image_url" for p in
                       payload["messages"][-1]["content"]) == expected
        raise ReachedCampaign
    monkeypatch.setattr(runner, "run_rq1_matched_campaign", campaign)
    with pytest.raises(ReachedCampaign):
        runner.main(["--plan", "unused", "--output-dir", str(tmp_path/"out"), "--allow-live-api"])
    assert len(list((tmp_path/"out").glob("*/private/c2_images/*.png"))) == 4
