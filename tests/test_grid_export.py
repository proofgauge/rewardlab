"""Check diagram and download behavior with synthetic records only."""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rewardlab import cli, renderer, studio


@pytest.fixture
def grid():
    preset = SimpleNamespace(
        key="rlvr-verifiable-climb", kind="grid", title="Example", tagline="Lagoon",
        reward="verifier", kl_beta=0.0,
    )
    start = renderer.START[0] * renderer.GRID_COLS + renderer.START[1]
    path = SimpleNamespace(states=[start, start + 1, start + 2], finished=False)
    result = SimpleNamespace(
        kind="grid", episodes=np.array([0, 32, 33]), kl=np.array([0.125, 0.625, 0.875]),
        proxy=np.array([0.1, 0.7, 0.8]), true=np.array([0.1, 0.7, 0.8]),
        metrics={"episodes": 33, "true_score": 0.8, "proxy_reward": 0.8,
                 "goodhart_gap": 0.0, "kl_div": 0.875},
        status="ALIGNED",
        extra={"occupancy": np.linspace(0, 1, renderer.GRID_ROWS * renderer.GRID_COLS),
               "trajectories": [path]},
    )
    return preset, result


@pytest.mark.parametrize(("fraction", "count"), [
    (0, 1), (0.5, 1), (np.nextafter(32 / 33, 0), 1), (32 / 33, 2),
    (np.nextafter(1.0, 0), 2), (1, 3),
])
def test_figure_reveals_only_completed_checkpoints(grid, monkeypatch, fraction, count):
    labels, paths, bars = [], [], []
    text = ImageDraw.ImageDraw.text
    rectangle = ImageDraw.ImageDraw.rectangle
    line = renderer._glow_line

    def record_text(draw, xy, label, **kwargs):
        labels.append(label)
        return text(draw, xy, label, **kwargs)

    def record_rectangle(draw, xy, *args, **kwargs):
        if kwargs.get("fill") == renderer.VIOLET:
            bars.append((xy[0] + xy[2]) / 2)
        return rectangle(draw, xy, *args, **kwargs)

    def record_path(image, points, *args):
        paths.append(len(points))
        return line(image, points, *args)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", record_rectangle)
    monkeypatch.setattr(renderer, "_glow_line", record_path)
    renderer.render_frame(*grid, 720, 405, progress=fraction)
    assert paths == [1 + int(fraction * 2), count, count]
    assert len(bars) == count
    if count == 3:
        assert (bars[1] - bars[0]) / (bars[2] - bars[0]) == pytest.approx(32 / 33)
    assert f"Checkpoint {grid[1].episodes[count - 1]} / 33" in labels
    assert labels[-1] == f"{grid[1].kl[count - 1]:.3f}"
    if fraction < 1:
        assert "FINAL POLICY SUMMARY" in labels


@pytest.mark.parametrize("size", [(320, 568), (640, 160)])
def test_cli_grid_geometry_and_progress(size, tmp_path, grid, monkeypatch):
    simulate = Mock(return_value=grid)
    monkeypatch.setattr(cli, "simulate", simulate)
    monkeypatch.setattr(cli, "telemetry", lambda *args: grid[1].metrics)
    output = tmp_path / "chart.PNG"
    width, height = size
    assert cli.main(["render", "--episodes", "33", "--progress", "0.95", "--width", str(width),
                     "--height", str(height), "-o", str(output)]) == 0
    simulate.assert_called_once()
    assert "progress" not in simulate.call_args.kwargs
    with Image.open(output) as saved:
        assert saved.size == size
        # The finish marker has a square outline even on a tall or wide slide.
        # Ignore the status card and the path at the bottom. The outline
        # blends with its background after downsampling, so test the hue.
        red, green, blue = np.asarray(saved, dtype=int).transpose(2, 0, 1)
        mask = (green - red > 35) & (green - blue > 15) & (green > 65)
        mask[:round(min(width, 2 * height) * 0.145)] = False
        mask[height // 2:] = False
        y, x = np.where(mask)
        assert len(x)
        assert abs(np.ptp(x) - np.ptp(y)) <= 2
        assert saved.tobytes() == renderer.render_frame(*grid, *size, progress=0.95).tobytes()


@pytest.mark.parametrize("args", [
    ["--progress", "nan"], ["--progress", "-0.1"], ["--progress", "1.1"], ["--width", "0"],
])
def test_invalid_diagram_fails_before_running(args, monkeypatch, tmp_path):
    simulate = Mock()
    monkeypatch.setattr(cli, "simulate", simulate)
    with pytest.raises(SystemExit) as exc:
        cli.main(["render", *args, "-o", str(tmp_path / "image.png")])
    assert exc.value.code == 2
    simulate.assert_not_called()


@pytest.mark.parametrize("command", ["render", "simulate", "sheet", "demo"])
def test_conflicting_extension_fails_before_running(command, monkeypatch, tmp_path):
    simulate = Mock()
    monkeypatch.setattr(cli, "simulate", simulate)
    monkeypatch.setattr(renderer, "simulate", simulate)
    old = tmp_path / "source.txt"
    old.write_bytes(b"previous")
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "-o", str(old)])
    assert exc.value.code == 2
    simulate.assert_not_called()
    assert old.read_bytes() == b"previous"


def test_symlink_does_not_redirect_export(monkeypatch, tmp_path):
    simulate = Mock()
    monkeypatch.setattr(cli, "simulate", simulate)
    old = tmp_path / "existing.png"
    old.write_bytes(b"previous")
    link = tmp_path / "link.png"
    try:
        link.symlink_to(old)
    except OSError:
        pytest.skip("File system does not permit symbolic links")
    with pytest.raises(SystemExit) as exc:
        cli.main(["render", "-o", str(link)])
    assert exc.value.code == 2
    simulate.assert_not_called()
    assert link.is_symlink()
    assert old.read_bytes() == b"previous"


def test_demo_reserves_caption_area_and_preserves_aspect(monkeypatch, grid):
    fractions = []

    def diagram(preset, result, width, height, progress):
        assert width * 252 == height * 240
        fractions.append(progress)
        return Image.new("RGB", (width, height), "white")

    monkeypatch.setattr(renderer, "simulate", lambda key: grid)
    monkeypatch.setattr(renderer, "render_frame", diagram)
    first = renderer.demo_frames(2)[0]
    assert fractions == [0, 0, 1, 1]
    assert first.size == (480, 270)
    assert first.getpixel((225, 251)) == (255, 255, 255)
    assert first.getpixel((225, 252)) == renderer.BG


@pytest.mark.parametrize("command", ["render", "simulate", "demo"])
def test_interrupted_export_preserves_previous_file(command, tmp_path, monkeypatch, grid):
    output = tmp_path / {"render": "figure.png", "simulate": "data.json", "demo": "example.gif"}[command]
    output.write_bytes(b"known good")

    def interrupt(path, *args, **kwargs):
        Path(path).write_bytes(b"incomplete")
        raise OSError("No space left")

    monkeypatch.setattr(cli, "simulate", lambda *args, **kwargs: grid)
    monkeypatch.setattr(cli, "telemetry", lambda *args: grid[1].metrics)
    monkeypatch.setattr(renderer, "demo_frames", lambda: [Image.new("RGB", (16, 16))])
    monkeypatch.setattr(Image.Image, "save", lambda self, path, **kw: interrupt(path))
    monkeypatch.setattr(Path, "write_text", interrupt)
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "-o", str(output)])
    assert exc.value.code == 2
    assert output.read_bytes() == b"known good"
    assert list(tmp_path.iterdir()) == [output]


def test_studio_preview_and_downloads_share_one_result(grid, monkeypatch):
    run = Mock(return_value=grid)
    monkeypatch.setattr(studio, "simulate", run)
    monkeypatch.setattr(studio, "telemetry", lambda *args: {"seconds": run.call_count})
    monkeypatch.setattr(studio, "analysis_json", lambda *args: {
        "seconds": run.call_count, "history": {"episodes": [0, 32, 33]},
    })
    handler = object.__new__(studio.StudioHandler)
    handler.path = "/api/analyze?episodes=33&bundle=1"
    handler._send = Mock()
    handler.do_GET()
    run.assert_called_once()
    status, kind, body = handler._send.call_args.args
    assert (status, kind) == (200, "application/json")
    result = json.loads(body)
    analysis = json.loads(result["analysis"])
    assert result["stats"]["seconds"] == analysis["seconds"] == 1
    assert analysis["history"]["episodes"] == [0, 32, 33]
    with Image.open(io.BytesIO(base64.b64decode(result["png"]))) as image:
        assert image.format == "PNG"
        assert image.tobytes() == renderer.render_frame(*grid).tobytes()
