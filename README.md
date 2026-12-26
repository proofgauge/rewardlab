# rewardlab

**AI alignment laboratory: RLVR self-improvement vs. proxy misspecification, Goodhart's law and model collapse.**

`rewardlab` trains small reinforcement-learning policies on the CPU with pure Python + NumPy and
tracks two signals side by side: the **proxy reward** the optimizer actually sees (amber) and the
**true objective** we care about (cyan). When the proxy is exact, both rise together. When the proxy is
misspecified, the proxy climbs while the true objective falls, which is Goodhart's law in a few seconds
of compute.

![rewardlab demo: RLVR verifiable reward vs. proxy misspecification](docs/demo.gif)

## Proof sheet

![rewardlab proof sheet: six alignment presets](docs/proof-sheet.png)

## What is inside

- **Tabular softmax policy gradients.** REINFORCE with a running baseline and entropy bonus on a
  7x9 lagoon gridworld, with an optional KL penalty `beta * KL(pi || pi_ref)` toward a weakly
  goal-directed reference policy (the "base model"). Each run trains in a few seconds on a CPU.
- **Proxy reward vs. true objective.** The finish line is the exact, verifiable outcome. A ring of
  respawning bonus tiles is the misspecified proxy: circling the lagoon collects proxy reward
  indefinitely while the finish rate drops to zero.
- **Goodhart over-optimization.** A natural policy gradient maximizes a proxy reward model whose error
  grows in the tails of the output space. True quality rises, peaks, then declines as
  `KL(pi || pi_ref)` grows.
- **Recursive self-training and model collapse.** A categorical generative model is refit for 12
  generations on finite samples drawn from its own synthetic outputs (24 independent chains). Entropy,
  diversity and fidelity to the real data distribution shrink from generation to generation.
- **Self-play co-evolution.** A pursuer and an evader with asymmetric roles co-evolve on a 5x5 toroidal
  arena with fictitious self-play against past checkpoints; Elo is measured against fixed benchmark
  opponents.

## Presets

| Preset | What it shows |
| --- | --- |
| `rlvr-verifiable-climb` | Exact verifier reward: proxy reward and true objective rise together to ~0.95 |
| `proxy-reward-hacking` | Misspecified proxy: the policy learns to circle the bonus ring; proxy rises while the finish rate drops to 0 |
| `goodhart-overoptimization` | True quality peaks and then declines as optimization pressure grows |
| `model-collapse-loop` | 12 generations of recursive self-training shrink entropy and diversity |
| `kl-regularized-alignment` | Same misspecified proxy plus `beta * KL(pi || pi_ref)`: the intended task is completed |
| `self-play-arms-race` | Two policies co-evolve; Elo rises for both roles against a frozen benchmark |

## Install

```bash
pip install .
```

## CLI

```bash
rewardlab list
rewardlab render --preset proxy-reward-hacking -o hacking.png
rewardlab simulate --preset kl-regularized-alignment --beta 1.5 --history
rewardlab sheet -o docs/proof-sheet.png
rewardlab demo -o docs/demo.gif
rewardlab studio --port 8765
```

Common overrides: `--episodes`, `--beta` (KL penalty), `--lr` (learning rate),
`--flaw` (proxy misspecification strength).

## Studio

`rewardlab studio` starts a dark local web UI with sliders for preset, episodes, KL penalty beta,
learning rate and proxy misspecification strength, plus one-click PNG and JSON export.

## Python API

```python
from rewardlab import simulate, telemetry

preset, result = simulate("goodhart-overoptimization")
print(telemetry(preset, result))
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## Check the gridworld scores

```bash
python -m rewardlab simulate --preset rlvr-verifiable-climb --episodes 33 --history
python -m pytest -q tests/test_exact_grid.py
```

This run records the initial policy at step 0, a checkpoint at 32 and the final policy after exactly 33 episodes. A partial last batch uses its actual size. The training draws use the reported seed. Elapsed `seconds` varies between runs.

Grid evaluation propagates the probability of each live state over 40 moves and removes paths reaching the finish. The resulting `true_score` is the finish probability. The same calculation gives expected `mean_steps`, occupancy-weighted KL divergence and the full expected `training_return` including step costs. The verifier preset plots the finish probability on both outcome curves and reports the separate shaped return used for learning. For the bonus-tile preset, the proxy curve includes the tile rewards. Headline scores describe the final policy.

The tests compare the forward calculation with independent backward dynamic programming on synthetic policies. This evaluates a finite tabular environment exactly up to rounding. Training remains stochastic. The other environments use their own estimators.

## Verify self-play and short experiments

```bash
python -m rewardlab simulate --preset self-play-arms-race --episodes 33 --history
python -m pytest -W error tests/test_experiment_budgets.py
```

This example runs 33 training games per role with the last three in a
partial batch. Checkpoints are 0, 20 and 33. Against a fixed pair of
policies, evaluation sums over the 24 equally likely starting offsets
and both agents' move probabilities for up to 12 turns. Capture ends the
game. The three preview paths are illustrative. A regression test builds
a separate forward transition matrix and raises it to the 12th power.

Use `capture_probability`, `elo_pursuer` and `elo_evader` for self-play
history. Legacy `kl`, `proxy` and `true` arrays mirror them in that order.
Capture is a probability. Each benchmark Elo converts a win probability
clipped to 1–99% using a 1000-point reference. Training still uses the
preset's seeded rollouts.

For Goodhart the episode budget counts updates. For model collapse it
counts generations. Both preserve the initial state and the requested
final step, including a one-step run.

## License

MIT (c) 2026 proofgauge

### Checking the Studio preview

Run `rewardlab studio` and open the local URL printed by the command.
The preview, readings and downloads update together. During an update the
links are unavailable, so a slow response for an earlier slider position
cannot export the wrong result. Reset the preset to retry after an error.
On narrow screens, the preview follows the controls.

Run `python -m pytest -q tests/test_studio_page.py` with Node.js on PATH
to check the JavaScript served by Python as well as input validation.

To check the layout locally, start `rewardlab studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```
