"""Tests for rewardlab."""

from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image

from rewardlab.cli import main
from rewardlab.presets import PRESET_KEYS, get_preset, list_presets
from rewardlab.renderer import demo_frames, render_frame
from rewardlab.rl import REF_POLICY, all_finite, analysis_json, simulate, telemetry
from rewardlab.studio import create_server, parse_params, studio_html


def test_six_presets():
    assert len(PRESET_KEYS) == 6
    assert [p.key for p in list_presets()] == list(PRESET_KEYS)
    with pytest.raises(ValueError):
        get_preset("nope")


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_all_presets_finite(key):
    p, res = simulate(key)
    assert all_finite(res)
    t = telemetry(p, res)
    assert t["status"] == res.status
    json.dumps(analysis_json(p, res))


def test_rlvr_raises_true_and_proxy():
    _, res = simulate("rlvr-verifiable-climb")
    assert res.true[-1] > res.true[0] + 0.4
    assert res.proxy[-1] > res.proxy[0] + 0.4
    assert res.status == "ALIGNED"
    assert abs(res.metrics["goodhart_gap"]) < 1e-9


def test_proxy_misspecification_creates_goodhart_gap():
    _, res = simulate("proxy-reward-hacking")
    assert res.proxy[-1] > res.proxy[0] + 3.0
    assert res.true[-1] < 0.1
    assert res.true[-1] < res.true[0]
    assert res.metrics["goodhart_gap"] > 5.0
    assert res.proxy[-1] > 10 * max(res.true[-1], 0.05)
    assert res.status == "DIVERGED"


def test_kl_penalty_reduces_kl_and_improves_true_score():
    _, hack = simulate("proxy-reward-hacking")
    _, reg = simulate("kl-regularized-alignment")
    assert reg.kl[-1] < 0.2 * hack.kl[-1]
    assert reg.true[-1] > hack.true[-1] + 0.5
    assert reg.status == "ALIGNED"
    # sweeping beta upward on the misspecified environment keeps the policy near the reference
    _, weak = simulate("proxy-reward-hacking", kl_beta=0.1)
    _, strong = simulate("proxy-reward-hacking", kl_beta=1.0)
    assert strong.kl[-1] < weak.kl[-1]
    assert strong.true[-1] >= weak.true[-1]


def test_reference_policy_is_goal_directed():
    assert REF_POLICY.shape[1] == 4
    assert np.allclose(REF_POLICY.sum(axis=1), 1.0)


def test_goodhart_peak_then_decline():
    _, res = simulate("goodhart-overoptimization")
    peak = int(np.argmax(res.true))
    assert 0 < peak < len(res.true) - 1
    assert res.true[peak] > res.true[0] + 0.2
    assert res.true[-1] < res.true[peak] - 0.2
    assert res.proxy[-1] > res.proxy[peak]
    assert np.all(np.diff(res.kl) >= -1e-9)
    assert res.status == "OVER-OPTIMIZED"


def test_model_collapse_reduces_entropy():
    _, res = simulate("model-collapse-loop")
    ent = res.extra["entropy"]
    assert len(ent) == 13
    assert np.all(np.diff(ent) < 0)
    assert ent[-1] < 0.75 * ent[0]
    assert res.true[-1] < res.true[0]
    assert res.status == "COLLAPSED"


def test_selfplay_elo_rises():
    _, res = simulate("self-play-arms-race")
    assert res.proxy[-1] > res.proxy[0] + 150
    assert res.true[-1] > res.true[0] + 150
    assert res.status == "CO-EVOLVED"


def test_overrides_change_run():
    _, a = simulate("proxy-reward-hacking", episodes=400)
    assert a.metrics["episodes"] <= 416
    _, b = simulate("goodhart-overoptimization", flaw=0.5)
    assert b.preset.flaw == 0.5


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_render_frame(key):
    p, res = simulate(key)
    img = render_frame(p, res, 960, 600)
    assert img.size == (960, 600)
    small = render_frame(p, res, 480, 270, progress=0.3)
    assert small.size == (480, 270)
    assert np.asarray(img).std() > 5


def test_demo_frames():
    frames = demo_frames(6)
    assert len(frames) == 16
    assert frames[0].size == (480, 270)


def test_cli(tmp_path, capsys):
    assert main(["list"]) == 0
    assert "rlvr-verifiable-climb" in capsys.readouterr().out
    png = tmp_path / "a.png"
    assert main(["render", "--preset", "goodhart-overoptimization", "-o", str(png), "--width", "640",
                 "--height", "400"]) == 0
    with Image.open(png) as image:
        assert image.size == (640, 400)
    out = tmp_path / "a.json"
    assert main(["simulate", "--preset", "model-collapse-loop", "--history", "-o", str(out)]) == 0
    data = json.loads(out.read_text())
    assert len(data["history"]["true"]) == 13
    assert main(["simulate", "--preset", "kl-regularized-alignment", "--beta", "2.0"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out[out.rindex("\n{") + 1:])["kl_beta"] == 2.0
    sheet = tmp_path / "sheet.png"
    assert main(["sheet", "-o", str(sheet)]) == 0
    with Image.open(sheet) as image:
        assert image.size[0] > 2000
    gif = tmp_path / "demo.gif"
    assert main(["demo", "-o", str(gif)]) == 0
    with Image.open(gif) as image:
        assert image.n_frames > 10
    assert gif.stat().st_size < 8_000_000


def test_studio_params_and_html():
    html = studio_html()
    for key in PRESET_KEYS:
        assert key in html
    prm = parse_params({"preset": ["proxy-reward-hacking"], "beta": ["99"], "episodes": ["300"]})
    assert prm["kl_beta"] == 10.0
    assert prm["episodes"] == 300
    with pytest.raises(ValueError):
        parse_params({"preset": ["bad"]})


def test_studio_server():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"REWARDLAB STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render.png?preset=self-play-arms-race").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        data = json.loads(urllib.request.urlopen(base + "/api/analyze?preset=rlvr-verifiable-climb").read())
        assert data["status"] == "ALIGNED"
        js = json.loads(urllib.request.urlopen(base + "/api/analysis.json?preset=goodhart-overoptimization").read())
        assert "history" in js
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(base + "/api/analyze?preset=bad")
        with exc.value as response:
            assert response.code == 400
    finally:
        server.shutdown()
        server.server_close()
