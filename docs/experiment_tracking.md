# Experiment Tracking Summary

This file is the experiment ledger for the Space Invaders RL study. It connects each reported result to the config, seed set, training budget, evaluation protocol, output artifacts, and current interpretation.

## Shared Protocol

| Field | Value |
|---|---|
| Environment | `ALE/SpaceInvaders-v5` |
| Observation source | Atari pixel frames |
| Policy input | `CnnPolicy` with 4-frame stack for trained agents |
| Training reward | Clipped Atari reward |
| Evaluation reward | Raw Space Invaders score |
| Evaluation episodes | 50 full-game episodes per seed |
| Seed set | 1, 2, 3, 4, 5 |
| Evaluation seed rule | `1000 + seed` |
| Training terminal on life loss | Enabled |
| Evaluation terminal on life loss | Disabled |
| ALE frame skip | 1 |
| Atari wrapper frame skip | 4 |
| Sticky actions | Disabled |
| Aggregate output | `results/aggregate_summary.csv` |

The reported confidence intervals are bootstrap 95% intervals over seed-level mean scores, not over individual episodes. This treats each trained seed as the unit of replication.

## Experiment Matrix

| Experiment | Config | Seeds | Train Timesteps per Seed | Eval Episodes per Seed | Mean Score | 95% CI | Status | Primary Artifacts | Notes |
|---|---|---:|---:|---:|---:|---|---|---|---|
| Random baseline | `configs/random.yaml` | 5 | 0 | 50 | 156.96 | [151.00, 163.38] | Complete | `results/random/`, `runs/` | Chance baseline using the same evaluation environment path as trained agents. |
| PPO baseline | `configs/ppo.yaml` | 5 | 1,000,448 | 50 | 283.80 | [272.36, 292.52] | Complete | `results/ppo/`, `models/ppo/`, `tensorboard/ppo/`, `videos/ppo_seeds_1_to_5_grid.mp4` | Improves over random but underperforms DQN; several seeds show very narrow or repeated score bands. |
| DQN baseline | `configs/dqn.yaml` | 5 | 1,000,000 | 50 | 628.94 | [533.14, 738.04] | Complete | `results/dqn/`, `models/dqn/`, `tensorboard/dqn/`, `videos/dqn_seeds_1_to_5_grid.mp4` | Strong value-based baseline, with higher score and higher seed variance than PPO. |
| DQN fast exploration | `configs/ablations/dqn_fast_exploration.yaml` | 5 | 1,000,000 | 50 | 620.62 | [527.04, 717.90] | Complete | `results/ablations/dqn_fast_exploration/`, `models/ablations/dqn_fast_exploration/`, `videos/dqn_fast_exploration_seeds_1_to_5_grid.mp4` | Faster epsilon decay landed close to baseline DQN but did not improve mean score. |
| DQN slow exploration | `configs/ablations/dqn_slow_exploration.yaml` | 5 | 1,000,000 | 50 | 613.04 | [514.88, 698.82] | Complete | `results/ablations/dqn_slow_exploration/`, `models/ablations/dqn_slow_exploration/`, `videos/dqn_slow_exploration_seeds_1_to_5_grid.mp4` | Longer exploration did not beat baseline DQN under the fixed budget. |
| DQN large buffer | `configs/ablations/dqn_large_buffer.yaml` | 5 | 1,000,000 | 50 | 674.20 | [543.54, 832.54] | Complete | `results/ablations/dqn_large_buffer/`, `models/ablations/dqn_large_buffer/`, `videos/dqn_large_buffer_seeds_1_to_5_grid.mp4` | Best mean score; also the widest seed spread, driven by a strong seed 2. |
| DQN late learning start | `configs/ablations/dqn_late_learning_start.yaml` | 5 | 1,000,000 | 50 | 544.66 | [480.36, 618.96] | Complete | `results/ablations/dqn_late_learning_start/`, `models/ablations/dqn_late_learning_start/`, `videos/dqn_late_learning_start_seeds_1_to_5_grid.mp4` | Delaying gradient updates reduced useful learning time more than it improved replay quality. |

## Per-Seed Checks

The main aggregate table hides some important behavior, so the per-seed score summaries remain part of the audit trail.

| Experiment | Per-Seed Summary Files | Score CSV Files |
|---|---|---|
| Random baseline | `results/random/seed_*_summary.json` | `results/random/seed_*_scores.csv` |
| PPO baseline | `results/ppo/seed_*_summary.json` | `results/ppo/seed_*_scores.csv` |
| DQN baseline | `results/dqn/seed_*_summary.json` | `results/dqn/seed_*_scores.csv` |
| DQN ablations | `results/ablations/*/seed_*_summary.json` | `results/ablations/*/seed_*_scores.csv` |

These files are useful for checking seed instability, score distribution shape, episode length, and whether a condition's mean is driven by one standout seed.

## Interpretation Log

### Random Baseline

The random policy establishes the task scale and verifies that learned agents materially exceed chance behavior. Its tight seed interval is expected because no training instability is involved.

### PPO Baseline

PPO improves over random but remains far below every DQN condition. The unusual diagnostic signal is the narrow score distribution: PPO seeds 1, 2, and 5 produced zero episode-level standard deviation in the current summaries, and the 5-seed mean has much lower across-seed spread than DQN. This suggests a stable but weak deterministic policy pattern rather than a broad, high-scoring strategy.

Likely explanations to test:

- PPO is on-policy, so under a fixed 1M-step budget it may extract less reusable value from past Atari experience than DQN's replay buffer.
- Deterministic evaluation with fixed evaluation seeds can expose repetitive policy behavior and produce repeated trajectories.
- The PPO hyperparameters are controlled but not tuned specifically for this Atari setup.
- Reward clipping and terminal-on-life-loss training may encourage basic survival patterns without enough pressure toward aggressive scoring.

Follow-up checks:

- Re-evaluate PPO with stochastic action sampling and multiple evaluation seed sets.
- Inspect action distributions, especially firing frequency and lateral movement.
- Train PPO for a larger budget, such as 5M or 10M timesteps.
- Compare tuned Atari PPO settings against the current controlled baseline.

### DQN Baseline

DQN is the strongest main baseline and clears the random and PPO baselines by a wide margin. It is also much more variable across seeds, which is consistent with value-based Atari training under a modest local-compute budget.

### DQN Ablations

Large-buffer DQN is the best completed condition by mean score, but the wide confidence interval means the result should be treated as promising rather than definitive. Fast and slow exploration are close to baseline DQN, suggesting the exact epsilon decay rate mattered less than expected under this budget. Late learning start underperformed, consistent with spending too much of the 1M-step budget before useful gradient updates began.

## Artifact Notes

- `runs/` contains train, evaluate, and baseline manifests with resolved configs, runtime package versions, platform metadata, and output payloads.
- `tensorboard/` contains training logs for completed runs.
- `models/` contains final model artifacts and metadata.
- `videos/` contains grid videos for qualitative comparison across seeds.
- Generated artifacts should stay out of normal Git history unless published via release assets, Git LFS, or external storage.

## Current Open Questions

1. Does PPO still produce repeated score bands if evaluated with stochastic actions or additional evaluation seeds?
2. Does large-buffer DQN remain best with more seeds, or is the current advantage mostly driven by one strong seed?
3. Would longer training budgets change the PPO versus DQN ordering?
4. Which video-level behaviors best explain score differences: firing rate, movement range, avoided deaths, or invader-row pressure?
5. Can reward shaping for closest active invader rows reduce late-game failures without overfitting to one tactic?
