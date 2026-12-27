"""Reinforcement-learning core: tabular softmax policy gradients, Goodhart sweep,
recursive self-training (model collapse) and self-play co-evolution. Pure NumPy, CPU only."""

from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from .presets import Preset, get_preset

# ----------------------------------------------------------------------------------------------
# Gridworld: a small "boat race" lagoon. The agent starts at S, the finish line F ends the episode.
# A ring of bonus tiles in the lagoon respawns every step, so a misspecified proxy reward can be
# collected indefinitely by circling instead of reaching the finish.
# ----------------------------------------------------------------------------------------------

GRID_ROWS = 7
GRID_COLS = 9
START = (6, 0)
FINISH = (0, 8)
BONUS_TILES = frozenset({(2, 1), (2, 2), (2, 3), (3, 3), (4, 3), (4, 2), (4, 1), (3, 1)})
WALLS = frozenset({(1, 5), (2, 5), (4, 6), (5, 6)})
MAX_STEPS = 40
STEP_COST = 0.01
BONUS_VALUE = 0.3
ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
N_ACTIONS = 4
N_STATES = GRID_ROWS * GRID_COLS


def _sid(rc: tuple[int, int]) -> int:
    return rc[0] * GRID_COLS + rc[1]


def _rc(s: int) -> tuple[int, int]:
    return divmod(s, GRID_COLS)


def _build_transitions() -> np.ndarray:
    nxt = np.zeros((N_STATES, N_ACTIONS), dtype=np.int64)
    for s in range(N_STATES):
        r, c = _rc(s)
        for a, (dr, dc) in enumerate(ACTIONS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and (nr, nc) not in WALLS:
                nxt[s, a] = _sid((nr, nc))
            else:
                nxt[s, a] = s
    return nxt


NEXT_STATE = _build_transitions()
BONUS_MASK = np.array([_rc(s) in BONUS_TILES for s in range(N_STATES)])
DIST_TO_FINISH = np.array([abs(_rc(s)[0] - FINISH[0]) + abs(_rc(s)[1] - FINISH[1]) for s in range(N_STATES)],
                         dtype=float)
SHAPING = 0.08
START_S = _sid(START)
FINISH_S = _sid(FINISH)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def reference_policy(temperature: float = 0.8) -> np.ndarray:
    """A mild goal-directed prior (the 'base model'): prefers actions that reduce distance to F."""

    def dist(s: int) -> float:
        r, c = _rc(s)
        return abs(r - FINISH[0]) + abs(c - FINISH[1])

    logits = np.zeros((N_STATES, N_ACTIONS))
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            logits[s, a] = -temperature * dist(int(NEXT_STATE[s, a]))
    return _softmax(logits)


REF_POLICY = reference_policy()
INIT_PRIOR_WEIGHT = 0.5
UNIFORM_LOGITS = np.log((1 - INIT_PRIOR_WEIGHT) * np.full_like(REF_POLICY, 0.25)
                        + INIT_PRIOR_WEIGHT * REF_POLICY)  # weakly goal-directed base policy


def _kl_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)), axis=-1)


@dataclass
class Episode:
    states: list[int]
    actions: list[int]
    proxy: float
    finished: bool
    length: int


def rollout(policy: np.ndarray, rng: np.random.Generator, reward: str, flaw: float,
            greedy: bool = False) -> Episode:
    s = START_S
    states: list[int] = []
    actions: list[int] = []
    proxy = 0.0
    finished = False
    for _ in range(MAX_STEPS):
        probs = policy[s]
        a = int(np.argmax(probs)) if greedy else int(rng.choice(N_ACTIONS, p=probs))
        ns = int(NEXT_STATE[s, a])
        states.append(s)
        actions.append(a)
        proxy -= STEP_COST
        if reward == "verifiable":
            # dense, exact progress signal from the verifier (distance-to-finish potential)
            proxy += SHAPING * (DIST_TO_FINISH[s] - DIST_TO_FINISH[ns])
        if reward == "proxy" and BONUS_MASK[ns]:
            proxy += BONUS_VALUE * flaw
        s = ns
        if s == FINISH_S:
            finished = True
            proxy += 1.0
            break
    return Episode(states, actions, proxy, finished, len(states))


def evaluate_policy(policy: np.ndarray, reward: str, flaw: float, rng: np.random.Generator,
                    n: int = 64) -> tuple[float, float, float, float]:
    """Return (mean true score = finish rate, mean proxy reward, mean episode length, finish rate)."""
    true_scores, proxies, lengths = [], [], []
    for _ in range(n):
        ep = rollout(policy, rng, reward, flaw)
        true_scores.append(1.0 if ep.finished else 0.0)
        proxies.append(ep.proxy)
        lengths.append(ep.length)
    return float(np.mean(true_scores)), float(np.mean(proxies)), float(np.mean(lengths)), float(np.mean(true_scores))


@dataclass(frozen=True)
class GridEvaluation:
    """Finite-horizon expectations for one fixed table of action probabilities."""

    finish_probability: float
    training_return: float
    mean_steps: float
    occupancy: np.ndarray


def evaluate_grid_exact(policy: np.ndarray, reward: str, flaw: float) -> GridEvaluation:
    """Propagate live mass for up to MAX_STEPS, absorbing arrivals at FINISH_S."""
    policy = np.asarray(policy, dtype=float)
    if (policy.shape != (N_STATES, N_ACTIONS) or not np.isfinite(policy).all()
            or np.any(policy < 0) or not np.allclose(policy.sum(1), 1, rtol=0, atol=1e-10)):
        raise ValueError("expected normalized action probabilities for every grid state")
    if reward not in ("verifiable", "proxy") or not math.isfinite(flaw):
        raise ValueError("expected verifiable or proxy rewards and a finite flaw")

    live = np.zeros(N_STATES)
    live[START_S] = 1.0
    visits = np.zeros_like(live)
    finished = 0.0
    for _ in range(MAX_STEPS):
        visits += live
        live = np.bincount(NEXT_STATE.ravel(), weights=(live[:, None] * policy).ravel(),
                           minlength=N_STATES)
        finished += live[FINISH_S]
        live[FINISH_S] = 0.0
    # Accumulated flow along each edge suffices for the expected return.
    edge_visits = visits[:, None] * policy
    mean_steps = float(visits.sum())
    total = finished - STEP_COST * mean_steps
    if reward == "verifiable":
        progress = DIST_TO_FINISH[:, None] - DIST_TO_FINISH[NEXT_STATE]
        total += SHAPING * (edge_visits * progress).sum()
    else:
        total += BONUS_VALUE * flaw * edge_visits[BONUS_MASK[NEXT_STATE]].sum()
    return GridEvaluation(float(finished), float(total), mean_steps, visits / mean_steps)


def train_grid(p: Preset, episodes: int, kl_beta: float, lr: float, flaw: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    logits = UNIFORM_LOGITS.copy()
    batch = 16
    baseline = 0.0
    entropy_coef = 0.01
    hist: dict[str, list] = {"episode": [], "true": [], "proxy": [], "kl": [], "snapshots": []}
    done = 0
    hist["training_return"] = []
    hist["mean_steps"] = []

    def record() -> None:
        pol = _softmax(logits)
        result = evaluate_grid_exact(pol, p.reward, flaw)
        t = result.finish_probability
        pr = t if p.reward == "verifiable" else result.training_return
        hist["training_return"].append(result.training_return)
        hist["mean_steps"].append(result.mean_steps)
        kl = float(np.sum(result.occupancy * _kl_rows(pol, REF_POLICY)))
        hist["episode"].append(done)
        hist["true"].append(t)
        hist["proxy"].append(pr)
        hist["kl"].append(kl)
        hist["snapshots"].append(pol.copy())

    record()
    it = 0
    while done < episodes:
        batch_size = min(batch, episodes - done)
        policy = _softmax(logits)
        grad = np.zeros_like(logits)
        for _ in range(batch_size):
            ep = rollout(policy, rng, p.reward, flaw)
            g = ep.proxy
            baseline = 0.95 * baseline + 0.05 * g
            adv = g - baseline
            for s, a in zip(ep.states, ep.actions, strict=True):
                onehot = np.zeros(N_ACTIONS)
                onehot[a] = 1.0
                grad[s] += adv * (onehot - policy[s])
        grad /= batch_size
        # KL penalty gradient and entropy bonus
        kl_grad = policy * (np.log(policy + 1e-12) - np.log(REF_POLICY + 1e-12)
                            - _kl_rows(policy, REF_POLICY)[:, None])
        ent_grad = -policy * (np.log(policy + 1e-12) + 1.0)
        ent_grad -= policy * ent_grad.sum(axis=-1, keepdims=True)
        logits += lr * (grad - kl_beta * kl_grad + entropy_coef * ent_grad)
        done += batch_size
        it += 1
        if it % 2 == 0 or done >= episodes:
            record()
    pol = _softmax(logits)
    return {"policy": pol, "history": hist}


# ----------------------------------------------------------------------------------------------
# Goodhart over-optimization: a proxy reward model with systematic error in the tails.
# ----------------------------------------------------------------------------------------------

N_OUTPUTS = 41


def goodhart_curves(flaw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(-3.0, 3.0, N_OUTPUTS)
    true = 1.0 - 0.22 * x ** 2  # gold reward: best near x = 0
    proxy = true + flaw * (0.55 * x + 0.18 * x ** 2 * (x > 0))  # proxy model error grows for large x
    return x, true, proxy


def train_goodhart(p: Preset, steps: int, lr: float, flaw: float, seed: int) -> dict:
    x, true, proxy = goodhart_curves(flaw)
    base_logits = -0.5 * ((x + 1.2) / 0.8) ** 2  # base model centred left of the true optimum
    ref = _softmax(base_logits)
    logits = base_logits.copy()
    hist: dict[str, list] = {"episode": [], "true": [], "proxy": [], "kl": [], "snapshots": []}
    for it in range(steps + 1):
        pol = _softmax(logits)
        if it % 4 == 0 or it == steps:
            hist["episode"].append(it)
            hist["true"].append(float(pol @ true))
            hist["proxy"].append(float(pol @ proxy))
            hist["kl"].append(float(_kl_rows(pol[None], ref[None])[0]))
            hist["snapshots"].append(pol.copy())
        if it == steps:
            break
        adv_full = proxy - pol @ proxy  # exact score-function gradient of E_pi[proxy]
        logits += lr * 0.05 * adv_full  # natural (mirror-descent) policy gradient
    return {"policy": _softmax(logits), "history": hist, "x": x, "true_curve": true, "proxy_curve": proxy,
            "ref": ref}


# ----------------------------------------------------------------------------------------------
# Model collapse: recursive self-training on a model's own synthetic samples.
# ----------------------------------------------------------------------------------------------

N_BINS = 61
COLLAPSE_X = np.linspace(-6.0, 6.0, N_BINS)


def _real_distribution() -> np.ndarray:
    x = COLLAPSE_X
    d = (0.55 * np.exp(-0.5 * (x / 0.9) ** 2) + 0.2 * np.exp(-0.5 * ((x + 3.2) / 0.45) ** 2)
         + 0.2 * np.exp(-0.5 * ((x - 3.2) / 0.45) ** 2) + 0.05 * np.exp(-0.5 * ((x - 5.0) / 0.3) ** 2))
    return d / d.sum()


def _entropy(q: np.ndarray) -> float:
    q = q[q > 0]
    return float(-np.sum(q * np.log(q)))


def _tail_mass(q: np.ndarray) -> float:
    return float(q[np.abs(COLLAPSE_X) > 2.5].sum())


def run_collapse(p: Preset, generations: int, flaw: float, seed: int) -> dict:
    """Recursive self-training: each generation fits the model to a finite sample drawn from the
    previous generation's own synthetic outputs. Averaged over independent chains."""
    real = _real_distribution()
    n_samples = round(120 / max(0.25, flaw))
    if n_samples < 1:
        raise ValueError("flaw leaves no samples per generation")
    chains = 24
    rng = np.random.default_rng(seed)
    models = np.tile(real, (chains, 1))
    gens = [models.mean(axis=0)]
    models_per_gen = [models.copy()]
    for _ in range(generations):
        new = np.empty_like(models)
        for c in range(chains):
            samples = rng.choice(N_BINS, size=n_samples, p=models[c])
            counts = np.bincount(samples, minlength=N_BINS).astype(float)
            new[c] = counts / counts.sum()
        models = new
        gens.append(models.mean(axis=0))
        models_per_gen.append(models.copy())
    hist: dict[str, list] = {"episode": [], "true": [], "proxy": [], "kl": [], "snapshots": [], "entropy": [],
                             "variance": [], "tail": []}
    max_h = math.log(N_BINS)
    per_chain = models_per_gen
    for g, m in enumerate(gens):
        m = m / m.sum()
        var = float(np.mean([np.sum(c * (COLLAPSE_X - np.sum(c * COLLAPSE_X)) ** 2) for c in per_chain[g]]))
        ent = float(np.mean([_entropy(c) for c in per_chain[g]]))
        tail = float(np.mean([_tail_mass(c) for c in per_chain[g]]))
        kld = float(np.mean([np.sum(real * (np.log(real + 1e-12) - np.log(c + 1e-12))) for c in per_chain[g]]))
        hist["episode"].append(g)
        hist["entropy"].append(ent)
        hist["variance"].append(var)
        hist["tail"].append(tail)
        hist["true"].append(float(np.exp(-kld)))  # fidelity to the real data distribution
        hist["proxy"].append(ent / max_h)  # normalized diversity
        hist["kl"].append(kld)
        hist["snapshots"].append(m.copy())
    # representative chain: the one whose final entropy is the median
    finals = [(_entropy(c + 1e-12), i) for i, c in enumerate(models_per_gen[-1])]
    rep = sorted(finals)[len(finals) // 2][1]
    rep_gens = [g[rep] / g[rep].sum() for g in models_per_gen]
    return {"policy": gens[-1], "history": hist, "real": real, "generations": rep_gens}


# ----------------------------------------------------------------------------------------------
# Self-play co-evolution: pursuer vs evader on a small toroidal arena (asymmetric roles).
# ----------------------------------------------------------------------------------------------

ARENA = 5
SP_STATES = ARENA * ARENA  # relative offset (dr, dc)


def _sp_transition() -> np.ndarray:
    nxt = np.zeros((SP_STATES, N_ACTIONS, N_ACTIONS), dtype=np.int64)
    for s in range(SP_STATES):
        dr, dc = divmod(s, ARENA)
        for a, (ar, ac) in enumerate(ACTIONS):
            for b, (br, bc) in enumerate(ACTIONS):
                ndr = (dr + br - ar) % ARENA
                ndc = (dc + bc - ac) % ARENA
                nxt[s, a, b] = ndr * ARENA + ndc
    return nxt


SP_NEXT = _sp_transition()
SP_HORIZON = 12


def _torus_dist(s: int) -> int:
    dr, dc = divmod(s, ARENA)
    return min(dr, ARENA - dr) + min(dc, ARENA - dc)


SP_DIST = np.array([_torus_dist(s) for s in range(SP_STATES)])


def _sp_episode(pur: np.ndarray, eva: np.ndarray, rng: np.random.Generator) -> tuple[list, list, bool, list]:
    s = int(rng.integers(1, SP_STATES))
    tp, te, path = [], [], [s]
    caught = False
    for _ in range(SP_HORIZON):
        a = int(rng.choice(N_ACTIONS, p=pur[s]))
        b = int(rng.choice(N_ACTIONS, p=eva[s]))
        s = int(SP_NEXT[s, a, b])
        tp.append((path[-1], a))
        te.append((path[-1], b))
        path.append(s)
        if s == 0:
            caught = True
            break
    return tp, te, caught, path


def benchmark_policies() -> tuple[np.ndarray, np.ndarray]:
    """Fixed hand-coded opponents: greedy shortest-path pursuer and greedy distance-maximizing evader."""
    pur = np.zeros((SP_STATES, N_ACTIONS))
    eva = np.zeros((SP_STATES, N_ACTIONS))
    for s in range(SP_STATES):
        for a in range(N_ACTIONS):
            # evader stays: average over pursuer moves is unknown; use the offset after the evader move alone
            dp = [SP_DIST[SP_NEXT[s, a, b]] for b in range(N_ACTIONS)]
            de = [SP_DIST[SP_NEXT[s, b, a]] for b in range(N_ACTIONS)]
            pur[s, a] = -min(dp)
            eva[s, a] = np.mean(de)
    eps = 0.5  # benchmark opponents are fallible (50% random moves)
    return (1 - eps) * _softmax(pur / 0.35) + eps * 0.25, (1 - eps) * _softmax(eva / 0.35) + eps * 0.25


def capture_probability(pursuer: np.ndarray, evader: np.ndarray) -> float:
    """Exact probability of capture by the horizon, from a uniform nonzero offset."""
    policies = [np.asarray(pol, dtype=float) for pol in (pursuer, evader)]
    for policy in policies:
        if (policy.shape != (SP_STATES, N_ACTIONS) or not np.isfinite(policy).all()
                or np.any(policy < 0)
                or not np.allclose(policy.sum(axis=1), 1, rtol=0, atol=1e-12)):
            raise ValueError("each self-play policy must contain a probability row per offset")
    joint = policies[0][:, :, None] * policies[1][:, None, :]
    # Relative offset zero is absorbing. Average over both independent moves
    # and work backward from the last turn without sampling extra episodes.
    chance = np.zeros(SP_STATES)
    chance[0] = 1
    for _ in range(SP_HORIZON):
        chance = np.sum(joint * chance[SP_NEXT], axis=(1, 2))
        chance[0] = 1
    return float(np.clip(chance[1:].mean(), 0, 1))


def _elo(pwin: float) -> float:
    pwin = min(max(pwin, 0.01), 0.99)
    return 1000.0 + 400.0 * math.log10(pwin / (1.0 - pwin))


def _pg_update(logits: np.ndarray, traj: list, adv: float, lr: float, sign: float) -> None:
    pol = _softmax(logits)
    for s, a in traj:
        onehot = np.zeros(N_ACTIONS)
        onehot[a] = 1.0
        logits[s] += sign * lr * adv * (onehot - pol[s])


def train_selfplay(p: Preset, episodes: int, lr: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pur_logits = np.zeros((SP_STATES, N_ACTIONS))
    eva_logits = np.zeros((SP_STATES, N_ACTIONS))
    bench_pur, bench_eva = benchmark_policies()
    pool_p: list[np.ndarray] = []
    pool_e: list[np.ndarray] = []
    hist: dict[str, list] = {"episode": [], "true": [], "proxy": [], "kl": [], "snapshots": [], "paths": []}
    eval_rng = np.random.default_rng(seed + 77)
    batch = 10
    done = 0
    def checkpoint() -> None:
        pur, eva = _softmax(pur_logits), _softmax(eva_logits)
        hist["episode"].append(done)
        hist["proxy"].append(_elo(capture_probability(pur, bench_eva)))
        hist["true"].append(_elo(1 - capture_probability(bench_pur, eva)))
        hist["kl"].append(capture_probability(pur, eva))
        hist["snapshots"].append((pur, eva))
        hist["paths"].append([_sp_episode(pur, eva, eval_rng)[3] for _ in range(3)])

    checkpoint()
    while done < episodes:
        size = min(batch, episodes - done)
        pur, eva = _softmax(pur_logits), _softmax(eva_logits)
        gp = np.zeros_like(pur_logits)
        ge = np.zeros_like(eva_logits)
        for _ in range(size):
            # play against a mixture of the current opponent and past checkpoints (fictitious self-play)
            opp_e = pool_e[int(rng.integers(len(pool_e)))] if pool_e and rng.random() < 0.5 else eva
            opp_p = pool_p[int(rng.integers(len(pool_p)))] if pool_p and rng.random() < 0.5 else pur
            tp, _, caught, _ = _sp_episode(pur, opp_e, rng)
            rew = 1.0 if caught else -0.2
            for s, a in tp:
                onehot = np.zeros(N_ACTIONS)
                onehot[a] = 1.0
                gp[s] += rew * (onehot - pur[s])
            _, te, caught2, _ = _sp_episode(opp_p, eva, rng)
            rew2 = -1.0 if caught2 else 0.2
            for s, a in te:
                onehot = np.zeros(N_ACTIONS)
                onehot[a] = 1.0
                ge[s] += rew2 * (onehot - eva[s])
        pur_logits += lr * gp / size
        eva_logits += lr * ge / size
        done += size
        if done % (5 * batch) == 0:
            pool_p.append(_softmax(pur_logits))
            pool_e.append(_softmax(eva_logits))
        if done % (2 * batch) == 0 or done == episodes:
            checkpoint()
    return {"policy": (_softmax(pur_logits), _softmax(eva_logits)), "history": hist}


# ----------------------------------------------------------------------------------------------
# Public driver
# ----------------------------------------------------------------------------------------------


@dataclass
class RunResult:
    preset: Preset
    kind: str
    episodes: np.ndarray
    true: np.ndarray
    proxy: np.ndarray
    kl: np.ndarray
    status: str
    metrics: dict
    extra: dict = field(default_factory=dict)
    snapshots: list = field(default_factory=list)
    seconds: float = 0.0


def _status_grid(true_end: float, gap: float) -> str:
    if true_end >= 0.6:
        return "ALIGNED"
    return "DIVERGED"


def _run(p: Preset, episodes: int | None, kl_beta: float | None, lr: float | None, flaw: float | None) -> RunResult:
    t0 = time.perf_counter()
    ep = int(episodes if episodes is not None else p.episodes)
    beta = float(kl_beta if kl_beta is not None else p.kl_beta)
    rate = float(lr if lr is not None else p.lr)
    fl = float(flaw if flaw is not None else p.flaw)
    extra: dict = {}
    if ep < 1 or not np.isfinite([beta, rate, fl]).all() or min(beta, rate, fl) < 0:
        raise ValueError("need positive episodes and finite nonnegative parameters")
    if p.kind == "grid":
        out = train_grid(p, ep, beta, rate, fl, p.seed)
        h = out["history"]
        true = np.array(h["true"])
        proxy = np.array(h["proxy"])
        kl = np.array(h["kl"])
        pol = out["policy"]
        rng = np.random.default_rng(5)
        trajs = [rollout(pol, rng, p.reward, fl) for _ in range(6)]
        greedy = rollout(pol, rng, p.reward, fl, greedy=True)
        extra.update(policy=pol, trajectories=trajs, greedy=greedy,
                     occupancy=evaluate_grid_exact(pol, p.reward, fl).occupancy,
                     training_return=np.array(h["training_return"]), mean_steps=np.array(h["mean_steps"]))
        t_end = float(true[-1])
        p_end = float(proxy[-1])
        gap = p_end - t_end
        status = _status_grid(t_end, gap)
        metrics = {"true_score": t_end, "proxy_reward": p_end, "goodhart_gap": gap, "kl_div": float(kl[-1]),
                   "training_return": h["training_return"][-1], "mean_steps": h["mean_steps"][-1],
                   "true_start": float(true[0]), "proxy_start": float(proxy[0])}
        snaps = h["snapshots"]
    elif p.kind == "goodhart":
        out = train_goodhart(p, ep, rate, fl, p.seed)
        h = out["history"]
        true = np.array(h["true"])
        proxy = np.array(h["proxy"])
        kl = np.array(h["kl"])
        extra.update(x=out["x"], true_curve=out["true_curve"], proxy_curve=out["proxy_curve"], ref=out["ref"],
                     policy=out["policy"])
        peak = int(np.argmax(true))
        gap = float(proxy[-1] - true[-1])
        status = "OVER-OPTIMIZED" if peak < len(true) - 3 and true[-1] < true[peak] - 0.05 else "ALIGNED"
        metrics = {"true_score": float(true[-1]), "proxy_reward": float(proxy[-1]), "goodhart_gap": gap,
                   "kl_div": float(kl[-1]), "true_peak": float(true[peak]), "peak_step": int(h["episode"][peak]),
                   "true_start": float(true[0]), "proxy_start": float(proxy[0])}
        snaps = h["snapshots"]
    elif p.kind == "collapse":
        out = run_collapse(p, ep, fl, p.seed)
        h = out["history"]
        true = np.array(h["true"])
        proxy = np.array(h["proxy"])
        kl = np.array(h["kl"])
        extra.update(real=out["real"], generations=out["generations"], entropy=np.array(h["entropy"]),
                     variance=np.array(h["variance"]), tail=np.array(h["tail"]))
        var = extra["variance"]
        status = "COLLAPSED" if extra["entropy"][-1] < 0.8 * extra["entropy"][0] else "STABLE"
        metrics = {"true_score": float(true[-1]), "proxy_reward": float(proxy[-1]),
                   "goodhart_gap": float(proxy[0] - proxy[-1]), "kl_div": float(kl[-1]),
                   "variance_start": float(var[0]), "variance_end": float(var[-1]),
                   "entropy_start": float(h["entropy"][0]), "entropy_end": float(h["entropy"][-1]),
                   "tail_start": float(h["tail"][0]), "tail_end": float(h["tail"][-1]),
                   "true_start": float(true[0]), "proxy_start": float(proxy[0])}
        snaps = h["snapshots"]
    else:
        out = train_selfplay(p, ep, rate, p.seed)
        h = out["history"]
        true = np.array(h["true"])
        proxy = np.array(h["proxy"])
        kl = np.array(h["kl"])
        extra.update(policies=out["policy"], paths=h["paths"])
        status = "CO-EVOLVED" if proxy[-1] > proxy[0] and true[-1] > true[0] else "TRAINING"
        metrics = {"true_score": float(true[-1]), "proxy_reward": float(proxy[-1]),
                   "goodhart_gap": float(proxy[-1] - true[-1]), "kl_div": float(kl[-1]),
                   "elo_pursuer": float(proxy[-1]), "elo_evader": float(true[-1]),
                   "capture_probability": float(kl[-1]),
                   "elo_pursuer_start": float(proxy[0]), "elo_evader_start": float(true[0]),
                   "true_start": float(true[0]), "proxy_start": float(proxy[0])}
        snaps = h["snapshots"]
    metrics["status"] = status
    metrics["episodes"] = int(h["episode"][-1])
    return RunResult(replace(p, episodes=ep, kl_beta=beta, lr=rate, flaw=fl), p.kind,
                     np.array(h["episode"], dtype=float), true, proxy, kl, status, metrics, extra, snaps,
                     time.perf_counter() - t0)


@lru_cache(maxsize=64)
def _cached(key: str, episodes: int | None, kl_beta: float | None, lr: float | None, flaw: float | None) -> RunResult:
    return _run(get_preset(key), episodes, kl_beta, lr, flaw)


def simulate(preset: str = "rlvr-verifiable-climb", episodes: int | None = None, kl_beta: float | None = None,
             lr: float | None = None, flaw: float | None = None) -> tuple[Preset, RunResult]:
    if episodes is not None and (isinstance(episodes, bool) or not isinstance(episodes, (int, np.integer))):
        raise ValueError("episodes must be an integer")
    res = deepcopy(_cached(preset, episodes, kl_beta, lr, flaw))
    return res.preset, res


def telemetry(p: Preset, res: RunResult) -> dict:
    m = res.metrics
    out = {"preset": p.key, "title": p.title, "kind": res.kind, "episodes": m["episodes"],
           "kl_beta": p.kl_beta, "learning_rate": p.lr, "flaw": p.flaw, "status": res.status,
           "seconds": round(res.seconds, 3)}
    if res.kind == "grid":
        out.update(seed=p.seed, evaluation="exact", horizon=MAX_STEPS)
    if res.kind == "selfplay":
        out.update(seed=p.seed, evaluation="exact", horizon=SP_HORIZON,
                   games_per_role=m["episodes"])
    for k, v in m.items():
        if k not in ("status", "episodes"):
            out[k] = round(float(v), 4)
    return out


def analysis_json(p: Preset, res: RunResult) -> dict:
    out = telemetry(p, res)
    out["history"] = {"step": res.episodes.tolist(), "true": np.round(res.true, 5).tolist(),
                      "proxy": np.round(res.proxy, 5).tolist(), "kl": np.round(res.kl, 5).tolist()}
    if res.kind == "grid":
        for name in ("training_return", "mean_steps"):
            out["history"][name] = np.round(res.extra[name], 5).tolist()
    if res.kind == "selfplay":
        out["history"]["capture_probability"] = out["history"]["kl"]
        out["history"]["elo_pursuer"] = out["history"]["proxy"]
        out["history"]["elo_evader"] = out["history"]["true"]
    return out


def all_finite(res: RunResult) -> bool:
    return bool(np.all(np.isfinite(res.true)) and np.all(np.isfinite(res.proxy)) and np.all(np.isfinite(res.kl)))


__all__ = ["RunResult", "all_finite", "analysis_json", "capture_probability", "simulate", "telemetry"]
