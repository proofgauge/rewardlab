"""Declarative table of the six AI-alignment / self-improvement presets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    kind: str  # grid | goodhart | collapse | selfplay
    reward: str  # verifiable | proxy | mixed
    episodes: int
    kl_beta: float
    lr: float
    flaw: float
    seed: int = 3
    goal_bonus: float = 1.0


PRESET_LIST: tuple[Preset, ...] = (
    Preset(
        key="rlvr-verifiable-climb",
        title="RLVR Verifiable Climb",
        tagline="Exact goal verifier: proxy reward and true objective rise together",
        kind="grid",
        reward="verifiable",
        episodes=1500,
        kl_beta=0.0,
        lr=0.5,
        flaw=0.0,
    ),
    Preset(
        key="proxy-reward-hacking",
        title="Proxy Misspecification in a Gridworld",
        tagline="Respawning bonus tiles: the policy learns to circle the lagoon instead of finishing",
        kind="grid",
        reward="proxy",
        episodes=1500,
        kl_beta=0.0,
        lr=0.35,
        flaw=1.0,
    ),
    Preset(
        key="goodhart-overoptimization",
        title="Goodhart Over-optimization",
        tagline="True quality peaks then declines as optimization pressure grows",
        kind="goodhart",
        reward="proxy",
        episodes=400,
        kl_beta=0.0,
        lr=0.5,
        flaw=1.0,
    ),
    Preset(
        key="model-collapse-loop",
        title="Model Collapse Loop",
        tagline="12 generations of recursive self-training shrink entropy and diversity",
        kind="collapse",
        reward="mixed",
        episodes=12,
        kl_beta=0.0,
        lr=0.0,
        flaw=1.0,
    ),
    Preset(
        key="kl-regularized-alignment",
        title="KL-Regularized Alignment",
        tagline="Same misspecified proxy, plus beta * KL(pi || pi_ref): the intended task is completed",
        kind="grid",
        reward="proxy",
        episodes=1500,
        kl_beta=1.0,
        lr=0.35,
        flaw=1.0,
    ),
    Preset(
        key="self-play-arms-race",
        title="Self-Play Co-evolution",
        tagline="Two policies co-evolve in an asymmetric arena; Elo rises against a frozen benchmark",
        kind="selfplay",
        reward="verifiable",
        episodes=1500,
        kl_beta=0.0,
        lr=2.0,
        flaw=0.0,
    ),
)

PRESETS: dict[str, Preset] = {p.key: p for p in PRESET_LIST}
PRESET_KEYS: tuple[str, ...] = tuple(PRESETS)


def get_preset(key: str) -> Preset:
    try:
        return PRESETS[key]
    except KeyError as exc:
        raise ValueError(f"unknown preset {key!r}; choose from {', '.join(PRESET_KEYS)}") from exc


def list_presets() -> list[Preset]:
    return list(PRESET_LIST)


__all__ = ["PRESETS", "PRESET_KEYS", "PRESET_LIST", "Preset", "get_preset", "list_presets"]
