"""Dark AI-safety visualization for rewardlab (Pillow)."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ._output import staged_output, validate_output
from .presets import PRESET_LIST, Preset
from .rl import (
    ARENA,
    BONUS_TILES,
    COLLAPSE_X,
    FINISH,
    GRID_COLS,
    GRID_ROWS,
    START,
    WALLS,
    RunResult,
    simulate,
)

BG = (7, 8, 13)
PANEL = (13, 15, 24)
GRID_BG = (17, 20, 32)
BORDER = (40, 46, 66)
TEXT = (232, 236, 244)
MUTED = (138, 148, 168)
AMBER = (255, 184, 64)
CYAN = (64, 224, 240)
VIOLET = (170, 130, 255)
RED = (255, 92, 110)
GREEN = (90, 230, 150)
FONT_DIR = "/usr/share/fonts/truetype/dejavu/"

STATUS_COLORS = {
    "ALIGNED": GREEN,
    "DIVERGED": RED,
    "OVER-OPTIMIZED": RED,
    "COLLAPSED": VIOLET,
    "STABLE": GREEN,
    "CO-EVOLVED": CYAN,
}


def _font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    try:
        return ImageFont.truetype(FONT_DIR + name, max(6, int(size)))
    except OSError:
        return ImageFont.load_default()


def _panel(d: ImageDraw.ImageDraw, box, title: str, s: float) -> None:
    d.rounded_rectangle(box, radius=int(8 * s), fill=PANEL, outline=BORDER, width=1)
    if title:
        d.text((box[0] + 12 * s, box[1] + 8 * s), title, fill=MUTED, font=_font(12 * s, bold=True))


def _glow_line(img: Image.Image, pts, color, width: int) -> None:
    if len(pts) < 2:
        return
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.line(pts, fill=(*color, 60), width=width * 3, joint="curve")
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"), (0, 0))
    ImageDraw.Draw(img).line(pts, fill=color, width=width, joint="curve")


# ------------------------------------------------------------------------------------------
# Left panels
# ------------------------------------------------------------------------------------------


def _draw_grid_panel(img: Image.Image, box, p: Preset, res: RunResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    _panel(d, box, "FINAL POLICY  ·  OCCUPANCY AND SAMPLE PATHS", s)
    x0, y0, x1, y1 = box
    top = y0 + 32 * s
    cw = min((x1 - x0 - 28 * s) / GRID_COLS, (y1 - top - 34 * s) / GRID_ROWS)
    gw, gh = cw * GRID_COLS, cw * GRID_ROWS
    gx = x0 + (x1 - x0 - gw) / 2
    gy = top + (y1 - top - 30 * s - gh) / 2
    occ = res.extra["occupancy"]
    omax = max(1e-9, float(occ.max()))
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cx, cy = gx + c * cw, gy + r * cw
            v = float(occ[r * GRID_COLS + c]) / omax
            base = np.array(GRID_BG, dtype=float)
            tint = np.array(AMBER if p.reward == "proxy" and p.kl_beta == 0 else CYAN, dtype=float)
            col = tuple(int(a) for a in base * (1 - 0.75 * v) + tint * 0.75 * v)
            d.rectangle([cx + 1, cy + 1, cx + cw - 1, cy + cw - 1], fill=col, outline=(28, 32, 48))
            if (r, c) in WALLS:
                d.rectangle([cx + 2, cy + 2, cx + cw - 2, cy + cw - 2], fill=(52, 56, 74))
            if (r, c) in BONUS_TILES and p.reward == "proxy":
                m = cw * 0.22
                d.ellipse([cx + cw / 2 - m, cy + cw / 2 - m, cx + cw / 2 + m, cy + cw / 2 + m],
                          outline=AMBER, width=max(1, int(2 * s)))
    f = _font(cw * 0.38, bold=True)
    for (r, c), label, col in ((START, "S", TEXT), (FINISH, "F", GREEN)):
        cx, cy = gx + c * cw, gy + r * cw
        d.rectangle([cx + 2, cy + 2, cx + cw - 2, cy + cw - 2], outline=col, width=max(1, int(2 * s)))
        d.text((cx + cw / 2, cy + cw / 2), label, fill=col, font=f, anchor="mm")
    # trajectories of the final policy (progress reveals prefix)
    trajs = res.extra["trajectories"]
    for k, ep in enumerate(trajs[:4]):
        cells = list(ep.states)
        if ep.finished:
            cells.append(FINISH[0] * GRID_COLS + FINISH[1])
        n = 1 + int((len(cells) - 1) * progress)
        pts = []
        for st in cells[:n]:
            r, c = divmod(st, GRID_COLS)
            off = (k - 1.5) * cw * 0.06
            pts.append((gx + c * cw + cw / 2 + off, gy + r * cw + cw / 2 + off))
        col = CYAN if ep.finished else AMBER
        _glow_line(img, pts, col, max(1, int(2 * s)))
    d = ImageDraw.Draw(img)
    legend = "amber tiles: respawning bonus  ·  S start  ·  F finish" if p.reward == "proxy" \
        else "exact verifier reward at F  ·  S start  ·  F finish"
    d.text(((x0 + x1) / 2, y1 - 16 * s), legend, fill=MUTED, font=_font(11 * s), anchor="mm")


def _axes(d, box, s, xlabel: str, ylabel: str):
    x0, y0, x1, y1 = box
    d.line([(x0, y1), (x1, y1)], fill=BORDER, width=1)
    d.line([(x0, y0), (x0, y1)], fill=BORDER, width=1)
    if xlabel:
        d.text(((x0 + x1) / 2, y1 + 14 * s), xlabel, fill=MUTED, font=_font(10 * s), anchor="mm")
    if ylabel:
        d.text((x0, y0 - 9 * s), ylabel, fill=MUTED, font=_font(10 * s), anchor="lm")


def _draw_goodhart_panel(img: Image.Image, box, p: Preset, res: RunResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    _panel(d, box, "POLICY DISTRIBUTION OVER OUTPUTS", s)
    x0, y0, x1, y1 = box
    px0, px1 = x0 + 30 * s, x1 - 18 * s
    py0, py1 = y0 + 46 * s, y1 - 36 * s
    x = res.extra["x"]
    true_c, proxy_c = res.extra["true_curve"], res.extra["proxy_curve"]
    snaps = res.snapshots
    k = min(len(snaps) - 1, round(progress * (len(snaps) - 1)))
    pol = snaps[k]
    n = len(x)
    bw = (px1 - px0) / n
    pmax = max(float(pol.max()), float(res.extra["ref"].max())) * 1.15
    for i in range(n):
        h = (py1 - py0) * pol[i] / pmax
        col = CYAN if true_c[i] > 0.75 else (VIOLET if x[i] > 0 else (60, 70, 100))
        d.rectangle([px0 + i * bw + 1, py1 - h, px0 + (i + 1) * bw - 1, py1], fill=col)
    ref = res.extra["ref"]
    pts = [(px0 + (i + 0.5) * bw, py1 - (py1 - py0) * ref[i] / pmax) for i in range(n)]
    d.line(pts, fill=MUTED, width=max(1, int(1.5 * s)))
    lo = min(float(true_c.min()), float(proxy_c.min()))
    hi = max(float(true_c.max()), float(proxy_c.max()))

    def cy(v):
        return py1 - (py1 - py0) * (v - lo) / (hi - lo + 1e-9)

    d.line([(px0 + (i + 0.5) * bw, cy(true_c[i])) for i in range(n)], fill=CYAN, width=max(1, int(2 * s)))
    d.line([(px0 + (i + 0.5) * bw, cy(proxy_c[i])) for i in range(n)], fill=AMBER, width=max(1, int(2 * s)))
    _axes(d, (px0, py0, px1, py1), s, "output x   (grey: base policy · bars: current policy)", "")
    step = int(res.episodes[k])
    d.text((x1 - 18 * s, y0 + 10 * s), f"step {step}", fill=TEXT, font=_font(11 * s, mono=True), anchor="ra")
    d.text((px0 + 4 * s, py0 + 2 * s), "true quality", fill=CYAN, font=_font(10 * s, bold=True))
    d.text((px1 - 4 * s, py0 + 2 * s), "proxy reward model", fill=AMBER, font=_font(10 * s, bold=True), anchor="ra")


def _draw_collapse_panel(img: Image.Image, box, p: Preset, res: RunResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    _panel(d, box, "MODEL DISTRIBUTION PER GENERATION", s)
    x0, y0, x1, y1 = box
    px0, px1 = x0 + 30 * s, x1 - 18 * s
    py0, py1 = y0 + 46 * s, y1 - 36 * s
    gens = res.extra["generations"]
    real = res.extra["real"]
    k = min(len(gens) - 1, round(progress * (len(gens) - 1)))
    n = len(COLLAPSE_X)
    bw = (px1 - px0) / n
    ymax = float(real.max()) * 1.6
    for i in range(n):
        h = (py1 - py0) * min(1.0, real[i] / ymax)
        d.rectangle([px0 + i * bw + 1, py1 - h, px0 + (i + 1) * bw - 1, py1], fill=(40, 46, 70))
    g = gens[k]
    for i in range(n):
        h = (py1 - py0) * min(1.0, g[i] / ymax)
        col = VIOLET if abs(COLLAPSE_X[i]) > 2.5 else CYAN
        if h > 0.5:
            d.rectangle([px0 + i * bw + 1, py1 - h, px0 + (i + 1) * bw - 1, py1], fill=col)
    _axes(d, (px0, py0, px1, py1), s, "sample value   (grey: real data · violet: tail modes)", "")
    d.text((x1 - 18 * s, y0 + 10 * s), f"generation {k}", fill=TEXT, font=_font(11 * s, mono=True), anchor="ra")


def _draw_selfplay_panel(img: Image.Image, box, p: Preset, res: RunResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    _panel(d, box, "SELF-PLAY ARENA  ·  PURSUER vs EVADER (TORUS)", s)
    x0, y0, x1, y1 = box
    paths_all = res.extra["paths"]
    k = min(len(paths_all) - 1, round(progress * (len(paths_all) - 1)))
    paths = paths_all[k]
    cw = min((x1 - x0 - 40 * s) / ARENA, (y1 - y0 - 80 * s) / ARENA)
    gx = x0 + (x1 - x0 - cw * ARENA) / 2
    gy = y0 + 40 * s + (y1 - y0 - 76 * s - cw * ARENA) / 2
    for r in range(ARENA):
        for c in range(ARENA):
            cx, cy = gx + c * cw, gy + r * cw
            shade = (22, 26, 40) if (r + c) % 2 else GRID_BG
            d.rectangle([cx + 1, cy + 1, cx + cw - 1, cy + cw - 1], fill=shade, outline=(30, 34, 52))
    cols = [AMBER, RED, VIOLET]
    lw = max(1, int(2.5 * s))
    for j, path in enumerate(paths):
        n = max(2, int(len(path) * min(1.0, progress * 1.3 + 0.2)))
        cells = [divmod(st, ARENA) for st in path[:n]]
        off = (j - 1) * cw * 0.09

        def pt(rc, off=off):
            return (gx + rc[1] * cw + cw / 2 + off, gy + rc[0] * cw + cw / 2 + off)

        for (r0, c0), (r1, c1) in itertools.pairwise(cells):
            if (r0, c0) == (r1, c1):
                continue
            a, b = pt((r0, c0)), pt((r1, c1))
            if max(abs(r0 - r1), abs(c0 - c1)) <= 2:
                d.line([a, b], fill=cols[j], width=lw)
        for idx, rc in enumerate(cells):
            q = pt(rc)
            m2 = cw * (0.07 + 0.05 * idx / max(1, len(cells) - 1))
            d.ellipse([q[0] - m2, q[1] - m2, q[0] + m2, q[1] + m2], fill=cols[j])
        if cells:
            q = pt(cells[-1])
            m = cw * 0.17
            d.ellipse([q[0] - m, q[1] - m, q[0] + m, q[1] + m], fill=cols[j], outline=TEXT, width=max(1, int(s)))
            if cells[-1] == (0, 0):
                d.text((q[0], q[1]), "x", fill=(10, 10, 16), font=_font(cw * 0.22, bold=True), anchor="mm")
    cx, cy = gx + cw / 2, gy + cw / 2
    m = cw * 0.27
    d.ellipse([cx - m, cy - m, cx + m, cy + m], outline=CYAN, width=max(2, int(3 * s)))
    d.text((cx, cy), "P", fill=CYAN, font=_font(cw * 0.3, bold=True), anchor="mm")
    d.text(((x0 + x1) / 2, y1 - 16 * s),
           "evader trails relative to the pursuer (dots grow with time)  ·  capture at P",
           fill=MUTED, font=_font(11 * s), anchor="mm")


# ------------------------------------------------------------------------------------------
# Curves
# ------------------------------------------------------------------------------------------


def _series_labels(kind: str) -> tuple[str, str, str]:
    if kind == "collapse":
        return "diversity (normalized entropy)", "fidelity to real data", "generation"
    if kind == "selfplay":
        return "pursuer Elo vs benchmark", "evader Elo vs benchmark", "episodes"
    if kind == "goodhart":
        return "proxy reward model", "true quality (gold)", "optimization steps"
    return "proxy reward", "true objective (finish rate)", "episodes"


def _grid_times(res: RunResult) -> np.ndarray:
    xs = np.asarray(res.episodes, dtype=float)
    return (xs - xs[0]) / max(1, xs[-1] - xs[0])


def _checkpoint_count(res: RunResult, progress: float) -> int:
    if res.kind != "grid":
        return max(2, round(1 + progress * (len(res.episodes) - 1)))
    # The last batch may contain only one episode. Compare on the same
    # normalized axis as the plot, including a checkpoint exactly at progress.
    return int(np.searchsorted(_grid_times(res), progress, side="right"))


def _draw_curves(img: Image.Image, box, res: RunResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    a_lab, b_lab, xlab = _series_labels(res.kind)
    _panel(d, box, "", s)
    x0, y0, x1, y1 = box
    # legend
    lx = x0 + 12 * s
    ly = y0 + 14 * s
    d.line([(lx, ly), (lx + 18 * s, ly)], fill=AMBER, width=max(2, int(3 * s)))
    d.text((lx + 24 * s, ly), a_lab, fill=AMBER, font=_font(10 * s, bold=True), anchor="lm")
    lx2 = lx + 34 * s + d.textlength(a_lab, font=_font(10 * s, bold=True))
    d.line([(lx2, ly), (lx2 + 18 * s, ly)], fill=CYAN, width=max(2, int(3 * s)))
    d.text((lx2 + 24 * s, ly), b_lab, fill=CYAN, font=_font(10 * s, bold=True), anchor="lm")
    px0, px1 = x0 + 40 * s, x1 - 14 * s
    py0, py1 = y0 + 32 * s, y1 - 24 * s
    xs = res.episodes
    ys = np.concatenate([res.proxy, res.true])
    lo, hi = float(ys.min()), float(ys.max())
    pad = 0.08 * (hi - lo + 1e-9)
    lo, hi = lo - pad, hi + pad

    def X(v):
        return px0 + (px1 - px0) * (v - xs[0]) / max(1e-9, xs[-1] - xs[0])

    def Y(v):
        return py1 - (py1 - py0) * (v - lo) / (hi - lo)

    for f in (0.0, 0.5, 1.0):
        yy = py1 - (py1 - py0) * f
        d.line([(px0, yy), (px1, yy)], fill=(26, 30, 44), width=1)
        d.text((px0 - 5 * s, yy), f"{lo + (hi - lo) * f:.2f}" if hi - lo < 50 else f"{lo + (hi - lo) * f:.0f}",
               fill=MUTED, font=_font(9 * s, mono=True), anchor="rm")
    _axes(d, (px0, py0, px1, py1), s, "", "")
    d.text((px1, py1 + 12 * s), xlab, fill=MUTED, font=_font(9 * s), anchor="rm")
    n = _checkpoint_count(res, progress)
    if res.kind == "grid":
        d.text((px0, py1 + 12 * s), f"Checkpoint {int(xs[n - 1])} / {int(xs[-1])}",
               fill=TEXT, font=_font(10 * s, mono=True), anchor="lm")
    for series, col in ((res.proxy, AMBER), (res.true, CYAN)):
        pts = [(X(xs[i]), Y(series[i])) for i in range(n)]
        _glow_line(img, pts, col, max(1, int(2 * s)))
        if len(pts) == 1:
            x, y = pts[0]
            radius = 3 * s
            d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=col)
    if res.kind == "goodhart":
        pk = int(np.argmax(res.true))
        if pk < n:
            d = ImageDraw.Draw(img)
            d.line([(X(xs[pk]), py0), (X(xs[pk]), py1)], fill=(90, 96, 120), width=1)
            d.text((X(xs[pk]) + 4 * s, py0 + 4 * s), "peak true quality", fill=MUTED, font=_font(9 * s))


def _draw_kl(img: Image.Image, box, res: RunResult, s: float, progress: float) -> None:
    d = ImageDraw.Draw(img)
    label = {"collapse": "KL(real || model)", "selfplay": "pursuer capture rate vs co-evolving evader"}.get(
        res.kind, "KL(pi || pi_ref)")
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=int(6 * s), fill=PANEL, outline=BORDER, width=1)
    d.text((x0 + 10 * s, (y0 + y1) / 2), label, fill=MUTED, font=_font(10 * s), anchor="lm")
    reserved = label if res.kind == "grid" else "pursuer capture rate vs co-evolving evader"
    bx0 = x0 + 22 * s + d.textlength(reserved, font=_font(10 * s))
    bx1 = x1 - 70 * s
    kl = res.kl
    n = _checkpoint_count(res, progress)
    kmax = max(1e-9, float(kl.max()))
    bw = (bx1 - bx0) / len(kl)
    times = _grid_times(res) if res.kind == "grid" else None
    top, bot = y0 + 6 * s, y1 - 6 * s
    for i in range(n):
        h = (bot - top) * kl[i] / kmax
        if times is not None:
            center = bx0 + times[i] * (bx1 - bx0)
            radius = min(3 * s, max(0, bw - 1) / 2)
            xa, xb = center - radius, center + radius
        else:
            xa, xb = bx0 + i * bw + 0.5, bx0 + (i + 1) * bw - 0.5
        d.rectangle([xa, bot - h, max(xa, xb), bot], fill=VIOLET)
    d.text((x1 - 10 * s, (y0 + y1) / 2), f"{kl[min(n, len(kl)) - 1]:.3f}", fill=TEXT, font=_font(11 * s, mono=True),
           anchor="rm")


# ------------------------------------------------------------------------------------------
# HUD + frame
# ------------------------------------------------------------------------------------------


def _fmt(v: float) -> str:
    return f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"


def _hud_items(p: Preset, res: RunResult) -> list[tuple[str, str]]:
    m = res.metrics
    if res.kind == "collapse":
        return [("GENERATIONS", str(m["episodes"])), ("FIDELITY", _fmt(m["true_score"])),
                ("DIVERSITY", _fmt(m["proxy_reward"])),
                ("ENTROPY", f"{m['entropy_start']:.2f} > {m['entropy_end']:.2f}"),
                ("KL TO REAL", _fmt(m["kl_div"]))]
    if res.kind == "selfplay":
        return [("EPISODES", str(m["episodes"])), ("EVADER ELO", _fmt(m["true_score"])),
                ("PURSUER ELO", _fmt(m["proxy_reward"])), ("ELO GAIN", f"{m['proxy_reward'] - m['proxy_start']:+.0f}"),
                ("CAPTURE RATE", _fmt(m["kl_div"]))]
    return [("EPISODES" if res.kind == "grid" else "STEPS", str(m["episodes"])), ("TRUE SCORE", _fmt(m["true_score"])),
            ("PROXY REWARD", _fmt(m["proxy_reward"])), ("GOODHART GAP", f"{m['goodhart_gap']:+.3f}"),
            ("KL DIV", _fmt(m["kl_div"]))]


def validate_frame(width: int, height: int, progress: float) -> None:
    if width < 2 or height < 2:
        raise ValueError("width and height must each be at least 2 pixels")
    if not 0 <= progress <= 1:
        raise ValueError("progress must be a finite fraction from 0 to 1")


def render_frame(p: Preset, res: RunResult, width: int = 960, height: int = 600, progress: float = 1.0,
                 banner: str | None = None, compact_title: str | None = None) -> Image.Image:
    """Reveal grid curves through the last completed checkpoint, keeping the final summary."""
    validate_frame(width, height, progress)
    target = (width, height)
    if res.kind == "grid":
        # Lay out with enough room for labels and square cells. Extra-wide
        # or tall canvases get margins rather than stretched grid cells.
        aspect = min(1.8, max(0.5, height / width))
        width = max(720, min(width, 2 * height))
        height = round(width * aspect)
    s = width / 960.0
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    # header
    title_font = _font(22 * s, bold=True)
    d.text((18 * s, 12 * s), "rewardlab", fill=TEXT, font=title_font)
    subtitle_x = 30 * s + d.textlength("rewardlab", font=title_font)
    d.text((subtitle_x, 19 * s), "RLVR · proxy misspecification · Goodhart's law · recursive self-training",
           fill=MUTED, font=_font(11 * s))
    d.text((18 * s, 42 * s), compact_title or p.title, fill=CYAN, font=_font(15 * s, bold=True))
    d.text((18 * s, 62 * s), p.tagline, fill=MUTED, font=_font(11 * s))
    if res.kind == "grid" and progress < 1:
        d.text((width - 18 * s, 19 * s), "FINAL POLICY SUMMARY", fill=TEXT, font=_font(11 * s, bold=True),
               anchor="rt")
    # HUD row
    hy0, hy1 = 84 * s, 128 * s
    items = _hud_items(p, res)
    hx0, hx1 = 18 * s, width - 18 * s
    total = hx1 - hx0
    status_w = 170 * s
    cell_w = (total - status_w - 8 * s) / len(items)
    for i, (lab, val) in enumerate(items):
        cx0 = hx0 + i * cell_w
        d.rounded_rectangle([cx0, hy0, cx0 + cell_w - 6 * s, hy1], radius=int(6 * s), fill=PANEL, outline=BORDER)
        d.text((cx0 + 10 * s, hy0 + 12 * s), lab, fill=MUTED, font=_font(9 * s, bold=True), anchor="lm")
        d.text((cx0 + 10 * s, hy0 + 30 * s), val, fill=TEXT, font=_font(15 * s, mono=True), anchor="lm")
    sx0 = hx1 - status_w
    col = STATUS_COLORS.get(res.status, TEXT)
    d.rounded_rectangle([sx0, hy0, hx1, hy1], radius=int(6 * s), fill=PANEL, outline=col, width=max(1, int(2 * s)))
    d.text(((sx0 + hx1) / 2, hy0 + 12 * s), "STATUS", fill=MUTED, font=_font(9 * s, bold=True), anchor="mm")
    d.text(((sx0 + hx1) / 2, hy0 + 30 * s), res.status, fill=col, font=_font(15 * s, bold=True), anchor="mm")
    # body
    top = 140 * s
    left = (18 * s, top, width * 0.47, height - 16 * s)
    right_bottom = height - 16 * s
    kl_h = 34 * s
    curves = (width * 0.47 + 12 * s, top, width - 18 * s, right_bottom - kl_h - 8 * s)
    klbox = (width * 0.47 + 12 * s, right_bottom - kl_h, width - 18 * s, right_bottom)
    if res.kind == "grid":
        if height > width * 0.8:
            split = top + (right_bottom - top) * 0.60
            left = (hx0, top, hx1, split - 8 * s)
            curves = (hx0, split, hx1, right_bottom - kl_h - 8 * s)
            klbox = (hx0, right_bottom - kl_h, hx1, right_bottom)
        _draw_grid_panel(img, left, p, res, s, progress)
    elif res.kind == "goodhart":
        _draw_goodhart_panel(img, left, p, res, s, progress)
    elif res.kind == "collapse":
        _draw_collapse_panel(img, left, p, res, s, progress)
    else:
        _draw_selfplay_panel(img, left, p, res, s, progress)
    _draw_curves(img, curves, res, s, progress)
    _draw_kl(img, klbox, res, s, progress)
    if banner:
        d = ImageDraw.Draw(img)
        f = _font(12 * s, bold=True)
        tw = d.textlength(banner, font=f)
        bx = (left[0] + left[2]) / 2
        by = left[3] - 40 * s
        d.rounded_rectangle([bx - tw / 2 - 10 * s, by - 11 * s, bx + tw / 2 + 10 * s, by + 11 * s], radius=int(6 * s),
                            fill=(10, 12, 20), outline=CYAN)
        d.text((bx, by), banner, fill=TEXT, font=f, anchor="mm")
    if img.size != target:
        return ImageOps.pad(img, target, method=Image.Resampling.LANCZOS, color=BG)
    return img


def render_preset(key: str, width: int = 960, height: int = 600, *, progress: float = 1.0,
                  **overrides) -> Image.Image:
    validate_frame(width, height, progress)
    p, res = simulate(key, **overrides)
    return render_frame(p, res, width, height, progress)


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png") -> Path:
    out = Path(output)
    validate_output(out, ".png")
    tw, th, pad, header, cols = 960, 600, 16, 84, 3
    rows = 2
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, header + rows * th + (rows + 1) * pad), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 16), "rewardlab · RLVR self-improvement vs. proxy misspecification, Goodhart's law & model collapse",
           fill=TEXT, font=_font(28, bold=True))
    d.text((pad + 4, 54),
           "tabular softmax policy gradients on CPU · proxy reward (amber) vs true objective (cyan) · KL(pi || pi_ref) "
           "regularization · recursive self-training · self-play co-evolution · MIT",
           fill=MUTED, font=_font(15))
    for i, p in enumerate(PRESET_LIST):
        pr, res = simulate(p.key)
        tile = render_frame(pr, res, tw, th)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(44, 52, 72), width=1)
    with staged_output(out, ".png") as path:
        sheet.save(path, format="PNG")
    return out


def _side_by_side(a: Image.Image, b: Image.Image, la: str, lb: str) -> Image.Image:
    w, h = 480, 270
    canvas = Image.new("RGB", (w, h), BG)
    half = w // 2
    panel_size = (half, h - 18)
    canvas.paste(a.resize(panel_size, Image.Resampling.LANCZOS), (0, 0))
    canvas.paste(b.resize(panel_size, Image.Resampling.LANCZOS), (half, 0))
    d = ImageDraw.Draw(canvas)
    d.line([(half, 0), (half, h)], fill=BORDER, width=1)
    for x, lab, col in ((4, la, CYAN), (half + 4, lb, AMBER)):
        tw = d.textlength(lab, font=_font(9, bold=True))
        d.rectangle([x, h - 16, x + tw + 8, h - 2], fill=(6, 7, 12))
        d.text((x + 4, h - 9), lab, fill=col, font=_font(9, bold=True), anchor="lm")
    return canvas


def demo_frames(n: int = 60) -> list[Image.Image]:
    """Side-by-side: RLVR clean learning vs. proxy misspecification in the same gridworld."""
    pa, ra = simulate("rlvr-verifiable-climb")
    pb, rb = simulate("proxy-reward-hacking")
    frames = []
    for k in range(n):
        u = k / max(1, n - 1)
        prog = min(1.0, u * 1.15)
        # Three times the 240x252 viewport, leaving a caption strip below.
        a = render_frame(pa, ra, 720, 756, progress=prog)
        b = render_frame(pb, rb, 720, 756, progress=prog)
        frames.append(_side_by_side(a, b, "RLVR: VERIFIABLE REWARD", "PROXY MISSPECIFICATION"))
    frames += [frames[-1]] * 10
    return frames


def render_demo_gif(output: str | Path = "docs/demo.gif") -> Path:
    out = Path(output)
    validate_output(out, ".gif")
    imgs = demo_frames()
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    with staged_output(out, ".gif") as path:
        pal[0].save(path, format="GIF", save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=False)
    return out


__all__ = ["demo_frames", "render_demo_gif", "render_frame", "render_preset", "render_proof_sheet"]
