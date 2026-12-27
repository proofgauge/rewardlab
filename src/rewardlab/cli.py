"""Command-line interface for rewardlab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._output import staged_output, validate_output
from .presets import PRESET_KEYS, get_preset, list_presets
from .renderer import render_demo_gif, render_frame, render_proof_sheet, validate_frame
from .rl import analysis_json, simulate, telemetry
from .studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="rlvr-verifiable-climb", choices=PRESET_KEYS, help="Alignment preset")
    p.add_argument("--episodes", type=int, default=None, help="Episodes / steps / generations override")
    p.add_argument("--beta", type=float, default=None, help="KL penalty beta override")
    p.add_argument("--lr", type=float, default=None, help="Learning rate override")
    p.add_argument("--flaw", type=float, default=None, help="Proxy misspecification strength override")


def _kw(args: argparse.Namespace) -> dict:
    return {"episodes": args.episodes, "kl_beta": args.beta, "lr": args.lr, "flaw": args.flaw}


def _write(path: str, text: str) -> None:
    with staged_output(Path(path), ".json") as staged:
        staged.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rewardlab",
        description="RLVR self-improvement vs. proxy misspecification, Goodhart's law and model collapse lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the six alignment presets")

    p_ren = sub.add_parser("render", help="Render a preset to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=600)
    p_ren.add_argument("--progress", type=float, default=1.0,
                       help="Fraction of the grid episode axis to reveal (0 to 1, default 1)")
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_sim = sub.add_parser("simulate", help="Print or export training telemetry as JSON")
    _sim_args(p_sim)
    p_sim.add_argument("--history", action="store_true", help="Include the full training curves")
    p_sim.add_argument("-o", "--output", default=None, help="Output JSON path (default: stdout)")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all six presets")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the side-by-side demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:
    if args.command == "render":
        validate_frame(args.width, args.height, args.progress)
        if args.progress != 1 and get_preset(args.preset).kind != "grid":
            raise ValueError("--progress is only available for grid presets")
    if args.command in ("simulate", "render"):
        if args.output:
            validate_output(Path(args.output), ".png" if args.command == "render" else ".json")
        p, res = simulate(args.preset, **_kw(args))
    if args.command == "list":
        for p in list_presets():
            print(f"{p.key:26s} | {p.kind:8s} | episodes {p.episodes:5d} | beta {p.kl_beta:4.2f} | {p.title}")
        return 0
    if args.command == "render":
        img = render_frame(p, res, args.width, args.height, args.progress)
        out = Path(args.output)
        with staged_output(out, ".png") as staged:
            img.save(staged, format="PNG")
        print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(telemetry(p, res))}")
        return 0
    if args.command == "simulate":
        text = json.dumps(analysis_json(p, res) if args.history else telemetry(p, res), indent=1)
        if args.output:
            _write(args.output, text)
            print(f"Wrote JSON: {args.output}")
        else:
            print(text)
        return 0
    if args.command == "sheet":
        out = render_proof_sheet(args.output)
        print(f"Wrote proof sheet: {out}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.output)
        print(f"Wrote demo GIF: {out} ({out.stat().st_size / 1e6:.2f} MB)")
        return 0
    if args.command == "studio":
        run_studio(args.host, args.port)
        return 0
    return 1


__all__ = ["build_parser", "main"]
