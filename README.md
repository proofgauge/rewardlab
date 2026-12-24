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

## License

MIT (c) 2026 proofgauge
