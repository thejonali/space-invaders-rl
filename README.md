# ArcadeRL: Space Invaders Reinforcement Learning

ArcadeRL is a reproducible reinforcement learning project for Atari Space Invaders. It trains and evaluates agents from pixel observations on `ALE/SpaceInvaders-v5`, comparing a random baseline, PPO, DQN, and four DQN ablations under the same 5-seed evaluation protocol.

The project focuses on the full ML workflow: config-driven experiments, seeded training and evaluation, raw-score reporting, confidence intervals, manifests, plots, and gameplay videos. For the detailed methodology, preprocessing choices, ablation hypotheses, limitations, and per-seed tables, see [docs/technical_report.md](docs/technical_report.md).

## Result Snapshot

Each row reports 5 seeds and 50 full-game evaluation episodes per seed. Scores are raw Space Invaders scores from `results/aggregate_summary.csv`.

| Agent | Seeds | Episodes | Mean of Seed Means | 95% CI | Median Seed Mean | Worst Seed | Best Seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| DQN large buffer | 5 | 250 | 674.20 | [543.54, 832.54] | 610.70 | 507.70 | 957.70 |
| DQN | 5 | 250 | 628.94 | [533.14, 738.04] | 632.20 | 467.10 | 823.80 |
| DQN fast exploration | 5 | 250 | 620.62 | [527.04, 717.90] | 631.10 | 481.30 | 799.40 |
| DQN slow exploration | 5 | 250 | 613.04 | [514.88, 698.82] | 648.30 | 426.50 | 754.20 |
| DQN late learning start | 5 | 250 | 544.66 | [480.36, 618.96] | 511.20 | 453.20 | 687.40 |
| PPO | 5 | 250 | 283.80 | [272.36, 292.52] | 285.00 | 261.40 | 295.00 |
| Random | 5 | 250 | 156.96 | [151.00, 163.38] | 152.80 | 148.70 | 166.80 |

The best result came from the large-buffer DQN ablation. Baseline DQN, fast exploration, and slow exploration were close, while late learning start underperformed the other DQN variants.

## Demo

<video src="videos/dqn_large_buffer_seeds_1_to_5_grid.mp4" controls width="100%" title="DQN large-buffer seeds 1-5 comparison"></video>

If your Markdown viewer does not render the embedded video, open it directly: [DQN large-buffer seeds 1-5 grid](videos/dqn_large_buffer_seeds_1_to_5_grid.mp4).

Additional comparison videos:

| Video | Description |
|---|---|
| [DQN large-buffer seeds 1-5 grid](videos/dqn_large_buffer_seeds_1_to_5_grid.mp4) | Best-performing condition across 5 seeds |
| [DQN seeds 1-5 grid](videos/dqn_seeds_1_to_5_grid.mp4) | Baseline DQN across 5 seeds |
| [DQN fast-exploration seeds 1-5 grid](videos/dqn_fast_exploration_seeds_1_to_5_grid.mp4) | Faster epsilon decay ablation |
| [DQN slow-exploration seeds 1-5 grid](videos/dqn_slow_exploration_seeds_1_to_5_grid.mp4) | Slower epsilon decay ablation |
| [DQN late-learning-start seeds 1-5 grid](videos/dqn_late_learning_start_seeds_1_to_5_grid.mp4) | Delayed learning-start ablation |
| [PPO seeds 1-5 grid](videos/ppo_seeds_1_to_5_grid.mp4) | PPO across 5 seeds |

## What This Shows

- Pixel-based RL on an Atari environment using Stable-Baselines3 `CnnPolicy` agents.
- A fair 5-seed evaluation protocol with 50 raw-score episodes per seed.
- Controlled DQN ablations for exploration schedule, replay buffer size, and learning start.
- Reproducible CLI workflows with configs, seed overrides, manifests, summaries, plots, and videos.
- Practical artifact management: compact reviewer-facing results are committed, while full model and video artifacts stay outside normal Git history.

## Project Layout

```text
configs/          Experiment configs and DQN ablations
docs/             Technical report and project notes
src/arcade_rl/    Python package and CLI implementation
tests/            Unit tests for CLI, config validation, stats, manifests, metrics
models/           Generated final models and metadata
results/          Generated score CSVs, summaries, aggregate table, plots
runs/             Generated run manifests
videos/           Combined gameplay comparison videos
tensorboard/      Generated TensorBoard logs
```

Generated artifacts are ignored by Git by default. Keep compact result tables, plots, and one demo video in the repository; publish full trained models and bulk videos through GitHub Releases, external storage, or Git LFS when needed.

## Setup

Python 3.10-3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

If Atari ROM installation fails:

```bash
pip install autorom
AutoROM --accept-license
```

This project also works with `uv`:

```bash
uv sync
uv run pytest -q
```

## Quality Checks

The repository includes a GitHub Actions workflow that installs the package and runs the unit tests on pushes and pull requests.

## Quick Check

Run the test suite and lightweight environment checks before training:

```bash
make test
make env-check
make seed-smoke
```

`make seed-smoke` runs tiny seeded PPO, DQN, and DQN ablation jobs to catch broken configs, CLI overrides, paths, and dependencies before a long experiment.

## Reproduce the Study

Run the complete workflow:

```bash
make rl-experiment
```

Or run it in stages:

```bash
make seed-smoke
make rl-random-5
make rl-ppo-5
make rl-dqn-5
make rl-dqn-fast-exploration-5
make rl-dqn-slow-exploration-5
make rl-dqn-large-buffer-5
make rl-dqn-late-learning-start-5
make rl-aggregate
```

Approximate Mac M1 runtimes from the completed run:

| Target | What It Runs | Time |
|---|---|---:|
| `make rl-random-5` | Random baseline, 250 total episodes | ~1 min |
| `make rl-ppo-5` | 5 PPO seeds plus evaluation | 4h 57m 26s |
| `make rl-dqn-5` | 5 DQN seeds plus evaluation | 13h 43m 15s |
| `make rl-dqn-large-buffer-5` | Large replay buffer DQN ablation | 14h 24m 28s |
| `make rl-dqn-fast-exploration-5` | Fast epsilon decay DQN ablation | 14h 2m 35s |
| `make rl-dqn-slow-exploration-5` | Slow epsilon decay DQN ablation | 13h 34m 32s |
| `make rl-dqn-late-learning-start-5` | Later learning-start DQN ablation | 12h 56m 59s |

Aggregate and plot existing results:

```bash
make rl-aggregate
```

## CLI Examples

Train and evaluate one DQN seed:

```bash
arcade-rl train \
  --config configs/dqn.yaml \
  --seed 1 \
  --eval-seed 1001 \
  --run-name dqn_seed_1 \
  --model-dir models/dqn/seed_1 \
  --tensorboard-log tensorboard/dqn/seed_1

arcade-rl evaluate \
  --config configs/dqn.yaml \
  --model models/dqn/seed_1/final.zip \
  --seed 1 \
  --eval-seed 1001 \
  --run-name dqn_seed_1 \
  --episodes 50 \
  --output-path results/dqn/seed_1_scores.csv \
  --summary-path results/dqn/seed_1_summary.json
```

Validate configs:

```bash
arcade-rl validate-config --config configs/dqn.yaml --for-command train
arcade-rl validate-config --config configs/ppo.yaml --for-command train
arcade-rl validate-config --config configs/random.yaml --for-command baseline
```

## Current Limitations

- The study uses one Atari game and one main training budget.
- Hyperparameters are controlled but not exhaustively searched.
- PPO produced repeated narrow score bands across several seeds and needs deeper behavior inspection.
- Linting is not yet configured.

## Next Steps

1. Experiment with reward shaping for destroying invaders in the closest active row, since several games end when invaders descend too close.
2. Inspect PPO videos and additional evaluation seeds to understand the repeated-score behavior.
3. Add linting, config validation, and lightweight plot generation to CI.
4. Publish full trained models and bulk videos through release assets or external storage.

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
