import json

import numpy as np
import pytest

from rewardlab import rl
from rewardlab.cli import main


def backwards(policy, reward, flaw):
    """Backward dynamic programming, independent of forward occupancy."""
    nxt = rl.NEXT_STATE
    win = (nxt == rl.FINISH_S).astype(float)
    rewards = win - rl.STEP_COST
    if reward == "verifiable":
        rewards += rl.SHAPING * (rl.DIST_TO_FINISH[:, None] - rl.DIST_TO_FINISH[nxt])
    else:
        rewards += rl.BONUS_VALUE * flaw * rl.BONUS_MASK[nxt]
    values = np.zeros((rl.N_STATES, 3))
    signals = np.stack([win, rewards, np.ones_like(win)], axis=-1)
    for _ in range(rl.MAX_STEPS):
        values = np.sum(policy[:, :, None] * (signals + values[nxt]), axis=1)
        values[rl.FINISH_S] = 0
    return values[rl.START_S]


@pytest.mark.parametrize("reward", ["verifiable", "proxy"])
@pytest.mark.parametrize("seed", [5, 12, 23])
def test_forward_matches_backward_expectations(reward, seed):
    policy = np.random.default_rng(seed).dirichlet(np.ones(4), size=rl.N_STATES)
    result = rl.evaluate_grid_exact(policy, reward, .3)
    actual = [result.finish_probability, result.training_return, result.mean_steps]
    np.testing.assert_allclose(actual, backwards(policy, reward, .3), atol=1e-12)
    assert result.occupancy.sum() == pytest.approx(1)
    assert result.occupancy[rl.FINISH_S] == 0


@pytest.mark.parametrize("episodes", [1, 15, 16, 17, 33, 100])
def test_budget_summary_and_final_policy(episodes):
    p, run = rl.simulate(episodes=episodes)
    assert run.episodes[0] == 0
    assert run.episodes[-1] == episodes == run.metrics["episodes"]
    assert run.metrics["true_score"] == run.true[-1]
    assert run.metrics["training_return"] == run.extra["training_return"][-1]
    expected = backwards(run.extra["policy"], p.reward, p.flaw)
    assert run.true[-1] == pytest.approx(expected[0])
    assert run.metrics["mean_steps"] == pytest.approx(expected[2])


def test_returned_policy_cannot_poison_replay():
    _, run = rl.simulate(episodes=33)
    run.extra["policy"][:] = 0
    _, again = rl.simulate(episodes=33)
    np.testing.assert_allclose(again.extra["policy"].sum(axis=1), 1)


def test_short_render_and_history(tmp_path, capsys):
    assert main(["simulate", "--episodes", "1", "--history"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["history"]["step"] == [0, 1]
    assert data["evaluation"] == "exact"
    assert main(["render", "--episodes", "1", "-o", str(tmp_path / "one.png")]) == 0


def test_invalid_policy():
    with pytest.raises(ValueError):
        rl.evaluate_grid_exact(np.zeros_like(rl.REF_POLICY), "proxy", .1)
