import json

import numpy as np
import pytest

from rewardlab import rl
from rewardlab.cli import main

SELF_PLAY = "self-play-arms-race"
GOODHART = "goodhart-overoptimization"
COLLAPSE = "model-collapse-loop"


def forward(pursuer, evader):
    # Build a transition matrix directly from relative displacements.
    matrix = np.zeros((25, 25))
    matrix[0, 0] = 1
    for state in range(1, 25):
        row, col = divmod(state, 5)
        for a, (dr, dc) in enumerate(rl.ACTIONS):
            for b, (er, ec) in enumerate(rl.ACTIONS):
                dest = ((row + er - dr) % 5) * 5 + (col + ec - dc) % 5
                matrix[state, dest] += pursuer[state, a] * evader[state, b]
    return np.linalg.matrix_power(matrix, 12)[1:, 0].mean()


@pytest.mark.parametrize("seed", [3, 7, 13])
def test_exact_arena_against_forward_matrix(seed):
    rng = np.random.default_rng(seed)
    policies = rng.dirichlet([1] * 4, size=(2, 25))
    assert rl.capture_probability(*policies) == pytest.approx(forward(*policies), abs=1e-13)


def test_identical_fixed_moves_keep_relative_offset():
    policy = np.zeros((25, 4))
    policy[:, 0] = 1
    assert rl.capture_probability(policy, policy) == 0
    policy[9, 1] = 0.5
    with pytest.raises(ValueError):
        rl.capture_probability(policy, policy)


@pytest.mark.parametrize("name", [SELF_PLAY, GOODHART, COLLAPSE])
@pytest.mark.parametrize("episodes", [1, 7, 21])
def test_short_budget_and_final_step(name, episodes):
    p, run = rl.simulate(name, episodes=episodes)
    assert run.episodes[0] == 0
    assert run.episodes[-1] == p.episodes == run.metrics["episodes"] == episodes
    assert np.all(np.diff(run.episodes) > 0)
    if name == SELF_PLAY:
        for i, policies in enumerate(run.snapshots):
            assert run.kl[i] == pytest.approx(forward(*policies))
        np.testing.assert_array_equal(run.snapshots[-1], run.extra["policies"])
    if name == GOODHART:
        # A constant natural-gradient reward update is an exponential tilt.
        weights = run.extra["ref"] * np.exp(episodes * p.lr * 0.05 * run.extra["proxy_curve"])
        np.testing.assert_allclose(run.extra["policy"], weights / weights.sum())
        np.testing.assert_array_equal(run.snapshots[-1], run.extra["policy"])


@pytest.mark.parametrize("preset", [SELF_PLAY, GOODHART])
def test_zero_learning_rate_really_freezes_learning(preset):
    _, run = rl.simulate(preset, episodes=23, lr=0)
    np.testing.assert_array_equal(run.snapshots[0], run.snapshots[-1])
    np.testing.assert_array_equal(run.true, np.repeat(run.true[0], len(run.true)))


def test_cli_metadata_and_budget(capsys):
    assert main(["simulate", "--preset", SELF_PLAY, "--episodes", "33", "--history"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["history"]["step"] == [0, 20, 33]
    assert payload["games_per_role"] == 33
    assert payload["horizon"] == 12 and payload["evaluation"] == "exact"
    assert payload["history"]["capture_probability"] == payload["history"]["kl"]


@pytest.mark.parametrize("kwargs", [
    {"episodes": 0}, {"episodes": 1.1}, {"lr": np.nan}, {"lr": -1}, {"flaw": np.inf},
])
def test_invalid_budget_or_rate(kwargs):
    with pytest.raises(ValueError):
        rl.simulate(SELF_PLAY, **kwargs)
