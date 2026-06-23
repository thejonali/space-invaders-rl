# Technical Report

ArcadeRL trains reinforcement learning agents to play Atari Space Invaders from visual observations. This report tracks the experimental protocol, results, runtime, and limitations for the completed 5-seed PPO, DQN, DQN ablation, and random-baseline study.

## Abstract

This project evaluates reinforcement learning agents for `ALE/SpaceInvaders-v5` under a reproducible local-compute protocol. The study compares a random baseline, PPO, DQN, and four controlled DQN ablations across 5 seeds and 50 full-game evaluation episodes per seed. Large-buffer DQN produced the strongest mean score at 674.20, followed by baseline DQN at 628.94, fast-exploration DQN at 620.62, and slow-exploration DQN at 613.04. PPO improved over random but remained far below DQN at 283.80. The results show that replay-buffer capacity was the most useful tested DQN modification, while delaying DQN learning start hurt performance under the fixed 1M-step budget. The project emphasizes reproducibility, comparable evaluation, statistical uncertainty, and qualitative behavior review rather than claiming state-of-the-art Atari performance.

## Problem Statement

The project asks whether standard deep reinforcement learning agents can learn useful Space Invaders behavior from pixels under a local-compute budget, and whether the experiment can be made reproducible enough for another engineer to audit.

## Environment and Preprocessing

- Environment: `ALE/SpaceInvaders-v5`
- Observation: Atari image frames
- Action space: discrete Atari controls
- Reward: native Space Invaders game score during evaluation
- Training library: Stable-Baselines3
- Policy type: `CnnPolicy`

Key preprocessing choices:

| Setting | Value |
|---|---:|
| ALE frame skip | 1 |
| Atari wrapper frame skip | 4 |
| Sticky actions | Disabled |
| Frame stack | 4 |
| Training terminal on life loss | Enabled |
| Training reward clipping | Enabled |
| Evaluation terminal on life loss | Disabled |
| Evaluation reward clipping | Disabled |

The ALE frame skip is set to 1 and wrapper frame skip is set to 4 to avoid accidental double frame skipping.

## Algorithms

- Random policy baseline
- PPO with CNN policy
- DQN with CNN policy
- DQN ablations:
  - fast epsilon decay
  - slow epsilon decay
  - larger replay buffer
  - later learning start

## Evaluation Protocol

The current protocol evaluates each trained seed over 50 full-game episodes. Training uses clipped rewards, while evaluation reports raw Space Invaders score. The random baseline uses the same 5-seed, 50-episode-per-seed evaluation count.

The earlier project snapshot used one trained seed per algorithm and 20 evaluation episodes. Those legacy results are still useful as a checkpoint, but the stronger result set is the new 5-seed protocol.

## Reproducibility Controls

The experiment is controlled through YAML configs and CLI overrides rather than ad hoc scripts. Each long-running target sets the training seed, evaluation seed, run name, model directory, TensorBoard directory, score CSV path, and summary JSON path. Training and evaluation runs write manifests in `runs/` with runtime metadata, resolved config, seed, event type, package/platform context, and output payload.

Generated artifacts are organized by algorithm and seed:

```text
results/random/seed_*_scores.csv
results/ppo/seed_*_scores.csv
results/dqn/seed_*_scores.csv
results/ablations/*/seed_*_scores.csv
models/ppo/seed_*/
models/dqn/seed_*/
models/ablations/*/seed_*/
runs/
tensorboard/
videos/
```

The `seed-smoke` target validates the same seed/run-name/model/output override path used by the full experiment before expensive runs start. The aggregate command ignores unseeded top-level legacy score files, and the old one-off PPO/DQN score CSVs were archived under `results/legacy_top_level/`.

## Baseline Fairness

All reported agents use the same 5-seed, 50-episode-per-seed evaluation count. Trained agents evaluate through the shared evaluation environment wrapper with raw rewards, no reward clipping, and no terminal-on-life-loss. The random baseline now uses the same evaluation environment construction path instead of the raw environment path used by the early project snapshot.

The comparison is still intentionally modest: the random policy has no training budget, while PPO and DQN agents were trained for about 1M timesteps per seed. The random baseline is included to show the task scale and verify that learned policies materially exceed chance behavior, not as a compute-matched learning algorithm.

## Runtime on Mac M1

The PPO, DQN, and ablation stages were run on the Mac M1 machine. Each training target trains and evaluates one seed before moving to the next seed.

| Stage | Command | Completed | Train Time |
|---|---|---:|---:|
| Random baseline 5 seeds | `make rl-random-5` | Yes | No training; 250 eval episodes |
| PPO 5 seeds | `make rl-ppo-5` | Yes | 4h 57m 26s |
| DQN 5 seeds | `make rl-dqn-5` | Yes | 13h 43m 15s |
| DQN fast exploration 5 seeds | `make rl-dqn-fast-exploration-5` | Yes | 14h 2m 35s |
| DQN slow exploration 5 seeds | `make rl-dqn-slow-exploration-5` | Yes | 13h 34m 32s |
| DQN large buffer 5 seeds | `make rl-dqn-large-buffer-5` | Yes | 14h 24m 28s |
| DQN late learning start 5 seeds | `make rl-dqn-late-learning-start-5` | Yes | 12h 56m 59s |

PPO per-seed training time:

| Seed | Timesteps | Train Time |
|---:|---:|---:|
| 1 | 1,000,448 | 59m 52s |
| 2 | 1,000,448 | 59m 57s |
| 3 | 1,000,448 | 59m 22s |
| 4 | 1,000,448 | 58m 47s |
| 5 | 1,000,448 | 59m 28s |

Total PPO training time: 17,846.3 seconds, or 4.96 hours.

DQN per-seed training time:

| Seed | Timesteps | Train Time |
|---:|---:|---:|
| 1 | 1,000,000 | 2h 41m 48s |
| 2 | 1,000,000 | 2h 48m 43s |
| 3 | 1,000,000 | 2h 44m 22s |
| 4 | 1,000,000 | 2h 43m 56s |
| 5 | 1,000,000 | 2h 44m 26s |

Total DQN training time: 49,394.8 seconds, or 13.72 hours.

DQN fast-exploration ablation per-seed training time:

| Seed | Timesteps | Train Time |
|---:|---:|---:|
| 1 | 1,000,000 | 2h 41m 55s |
| 2 | 1,000,000 | 2h 59m 45s |
| 3 | 1,000,000 | 2h 49m 26s |
| 4 | 1,000,000 | 2h 46m 22s |
| 5 | 1,000,000 | 2h 45m 7s |

Total DQN fast-exploration training time: 50,554.7 seconds, or 14.04 hours.

DQN slow-exploration ablation per-seed training time:

| Seed | Timesteps | Train Time |
|---:|---:|---:|
| 1 | 1,000,000 | 2h 43m 33s |
| 2 | 1,000,000 | 2h 41m 21s |
| 3 | 1,000,000 | 2h 42m 43s |
| 4 | 1,000,000 | 2h 44m 34s |
| 5 | 1,000,000 | 2h 42m 20s |

Total DQN slow-exploration training time: 48,871.9 seconds, or 13.58 hours.

DQN large-buffer ablation per-seed training time:

| Seed | Timesteps | Train Time |
|---:|---:|---:|
| 1 | 1,000,000 | 2h 56m 30s |
| 2 | 1,000,000 | 2h 54m 8s |
| 3 | 1,000,000 | 2h 46m 47s |
| 4 | 1,000,000 | 3h 2m 17s |
| 5 | 1,000,000 | 2h 44m 45s |

Total DQN large-buffer training time: 51,868.0 seconds, or 14.41 hours.

DQN late-learning-start ablation per-seed training time:

| Seed | Timesteps | Train Time |
|---:|---:|---:|
| 1 | 1,000,000 | 2h 34m 25s |
| 2 | 1,000,000 | 2h 36m 52s |
| 3 | 1,000,000 | 2h 36m 53s |
| 4 | 1,000,000 | 2h 34m 37s |
| 5 | 1,000,000 | 2h 34m 11s |

Total DQN late-learning-start training time: 46,619.0 seconds, or 12.95 hours.

## Results

### Random Baseline 5-Seed Results

Each random seed was evaluated over 50 full-game episodes using raw Space Invaders score.

| Seed | Episodes | Mean Score | Median | Min | Best | Std Dev | Mean Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 148.70 | 120.00 | 15.00 | 445.00 | 99.96 | 528.44 |
| 2 | 50 | 164.10 | 155.00 | 15.00 | 490.00 | 96.27 | 521.58 |
| 3 | 50 | 152.40 | 150.00 | 15.00 | 410.00 | 81.94 | 523.14 |
| 4 | 50 | 152.80 | 135.00 | 35.00 | 625.00 | 101.53 | 525.80 |
| 5 | 50 | 166.80 | 135.00 | 25.00 | 515.00 | 113.24 | 535.14 |

Across the 5 random baseline seeds:

| Metric | Value |
|---|---:|
| Seed mean of episode means | 156.96 |
| Median seed mean | 152.80 |
| Std dev across seed means | 7.13 |
| 95% CI over seed means | [151.00, 163.38] |
| Worst seed mean | 148.70 |
| Best seed mean | 166.80 |
| Total evaluation episodes | 250 |

### PPO 5-Seed Results

Each PPO seed was evaluated over 50 episodes after training.

| Seed | Episodes | Mean Score | Median | Min | Best | Std Dev | Mean Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 295.00 | 295.00 | 295.00 | 295.00 | 0.00 | 532.04 |
| 2 | 50 | 285.00 | 285.00 | 285.00 | 285.00 | 0.00 | 720.42 |
| 3 | 50 | 261.40 | 295.00 | 175.00 | 315.00 | 48.16 | 892.26 |
| 4 | 50 | 292.60 | 250.00 | 250.00 | 420.00 | 62.19 | 548.14 |
| 5 | 50 | 285.00 | 285.00 | 285.00 | 285.00 | 0.00 | 720.44 |

Across the 5 PPO seeds:

| Metric | Value |
|---|---:|
| Seed mean of episode means | 283.80 |
| Median seed mean | 285.00 |
| Std dev across seed means | 11.90 |
| Worst seed mean | 261.40 |
| Best seed mean | 295.00 |
| Total evaluation episodes | 250 |

These PPO results are lower than the earlier single-seed PPO snapshot mean of 394.75. This is exactly why the multi-seed protocol matters: a single seed can overstate or understate policy quality.

### Why PPO Likely Underperformed DQN

PPO underperformed DQN by a wide margin under the fixed 1M-step local-compute budget: PPO reached a 283.80 mean of seed means, while baseline DQN reached 628.94 and large-buffer DQN reached 674.20. The result is not just a lower mean score. PPO also showed unusually narrow score bands, with seeds 1, 2, and 5 producing zero episode-level score standard deviation across 50 deterministic evaluation episodes.

The strongest evidence is therefore behavioral consistency at a weak score level. PPO appears to have learned a repeatable policy that improves over random play but does not discover the higher-scoring tactics found by DQN. The video review suggests conservative behavior: PPO often waits for invaders to align with its firing position instead of actively repositioning and pressuring dangerous rows. This can produce stable early survival and repeated scores without learning enough tactical movement to clear more invaders.

The likely technical causes are:

- **Sample reuse:** DQN reuses past transitions through its replay buffer, while PPO is on-policy. Under the same approximate 1M-step budget, DQN may extract more learning signal from Atari experience.
- **Evaluation determinism:** PPO was evaluated with deterministic actions and fixed evaluation seeds. If the learned policy falls into a narrow behavior pattern, deterministic evaluation can produce repeated trajectories and identical scores.
- **Hyperparameter fit:** PPO used controlled, reasonable hyperparameters, but they were not tuned deeply for Space Invaders. The current rollout length, batch size, learning rate, and update schedule may be too conservative for this environment and budget.
- **Reward and episode shaping:** Training uses clipped rewards and terminal-on-life-loss. This can help stability, but it may also make basic survival behavior sufficient unless the policy consistently discovers aggressive scoring opportunities.

These are hypotheses, not proof that PPO is intrinsically worse for Space Invaders. The next checks should evaluate PPO with stochastic action selection, add more evaluation seed sets, inspect action distributions for movement and firing frequency, and run a longer PPO budget such as 5M or 10M timesteps. If repeated score bands disappear under stochastic or multi-seed evaluation, the issue is partly evaluation-policy interaction. If they remain, the policy likely converged to a stable but weak local optimum.

### DQN 5-Seed Results

Each DQN seed was evaluated over 50 episodes after training.

| Seed | Episodes | Mean Score | Median | Min | Best | Std Dev | Mean Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 586.60 | 475.00 | 445.00 | 985.00 | 183.83 | 1006.12 |
| 2 | 50 | 635.00 | 600.00 | 425.00 | 845.00 | 153.36 | 1105.14 |
| 3 | 50 | 823.80 | 570.00 | 515.00 | 2345.00 | 616.91 | 1144.54 |
| 4 | 50 | 467.10 | 460.00 | 405.00 | 525.00 | 41.03 | 962.80 |
| 5 | 50 | 632.20 | 655.00 | 310.00 | 985.00 | 237.54 | 865.92 |

Across the 5 DQN seeds:

| Metric | Value |
|---|---:|
| Seed mean of episode means | 628.94 |
| Median seed mean | 632.20 |
| Std dev across seed means | 114.89 |
| Worst seed mean | 467.10 |
| Best seed mean | 823.80 |
| Total evaluation episodes | 250 |

DQN is substantially stronger than PPO under the current 5-seed protocol, but it is also more variable. Seed 3 has the highest mean and best single episode, while seed 4 is the weakest DQN seed and is still above every PPO seed mean.

## Ablation Study

The DQN ablation study tests four controlled changes while keeping the same environment, seed set, training budget, and evaluation protocol. Each ablation changes one major training setting relative to the baseline DQN configuration and is interpreted even when it underperforms.

### DQN Fast-Exploration Ablation Results

The fast-exploration ablation decays epsilon-greedy exploration faster than the baseline DQN schedule. It tests whether earlier exploitation improves performance or prematurely narrows behavior.

Each seed was evaluated over 50 episodes after training.

| Seed | Episodes | Mean Score | Median | Min | Best | Std Dev | Mean Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 631.10 | 625.00 | 515.00 | 770.00 | 110.53 | 986.02 |
| 2 | 50 | 522.90 | 545.00 | 445.00 | 575.00 | 52.12 | 1157.16 |
| 3 | 50 | 799.40 | 600.00 | 575.00 | 1210.00 | 294.88 | 1284.00 |
| 4 | 50 | 481.30 | 550.00 | 235.00 | 600.00 | 154.68 | 810.98 |
| 5 | 50 | 668.40 | 775.00 | 530.00 | 800.00 | 124.39 | 1032.46 |

Across the 5 fast-exploration seeds:

| Metric | Value |
|---|---:|
| Seed mean of episode means | 620.62 |
| Median seed mean | 631.10 |
| Std dev across seed means | 112.53 |
| Worst seed mean | 481.30 |
| Best seed mean | 799.40 |
| Total evaluation episodes | 250 |

Fast exploration landed close to baseline DQN but did not beat it on mean of seed means: baseline DQN scored 628.94, while fast exploration scored 620.62. It did improve over slow exploration's 613.04 mean, but the difference is small relative to the across-seed variability.

### DQN Slow-Exploration Ablation Results

The slow-exploration ablation keeps epsilon-greedy exploration high for longer than the baseline DQN schedule. It tests whether extended exploration improves discovery or slows exploitation.

Each seed was evaluated over 50 episodes after training.

| Seed | Episodes | Mean Score | Median | Min | Best | Std Dev | Mean Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 754.20 | 647.50 | 570.00 | 1020.00 | 205.25 | 1258.12 |
| 2 | 50 | 661.90 | 655.00 | 560.00 | 745.00 | 73.33 | 972.90 |
| 3 | 50 | 648.30 | 740.00 | 525.00 | 745.00 | 100.28 | 1058.20 |
| 4 | 50 | 426.50 | 460.00 | 320.00 | 545.00 | 89.90 | 948.42 |
| 5 | 50 | 574.30 | 575.00 | 445.00 | 655.00 | 70.48 | 835.90 |

Across the 5 slow-exploration seeds:

| Metric | Value |
|---|---:|
| Seed mean of episode means | 613.04 |
| Median seed mean | 648.30 |
| Std dev across seed means | 109.41 |
| Worst seed mean | 426.50 |
| Best seed mean | 754.20 |
| Total evaluation episodes | 250 |

Slow exploration did not beat baseline DQN on mean of seed means in this run: baseline DQN scored 628.94, while slow exploration scored 613.04. However, slow exploration improved over PPO by a wide margin and produced a strong seed 1 result.

### DQN Large-Buffer Ablation Results

The large-buffer ablation increases DQN replay-buffer capacity. It tests whether retaining more historical experience improves policy quality or adds noise under the fixed 1M-step budget.

Each seed was evaluated over 50 episodes after training.

| Seed | Episodes | Mean Score | Median | Min | Best | Std Dev | Mean Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 545.80 | 555.00 | 390.00 | 680.00 | 102.68 | 991.78 |
| 2 | 50 | 957.70 | 970.00 | 610.00 | 1475.00 | 303.28 | 1495.36 |
| 3 | 50 | 749.10 | 750.00 | 695.00 | 800.00 | 30.90 | 1007.16 |
| 4 | 50 | 610.70 | 600.00 | 495.00 | 770.00 | 105.08 | 1035.42 |
| 5 | 50 | 507.70 | 490.00 | 475.00 | 570.00 | 33.77 | 972.78 |

Across the 5 large-buffer seeds:

| Metric | Value |
|---|---:|
| Seed mean of episode means | 674.20 |
| Median seed mean | 610.70 |
| Std dev across seed means | 163.84 |
| Worst seed mean | 507.70 |
| Best seed mean | 957.70 |
| Total evaluation episodes | 250 |

Large-buffer DQN is the strongest completed run so far on mean of seed means, beating baseline DQN 674.20 to 628.94. It is also the most variable completed DQN condition, driven by a very strong seed 2 result.

### DQN Late-Learning-Start Ablation Results

The late-learning-start ablation delays the point where DQN begins gradient updates from replay. It tests whether collecting more random experience before learning stabilizes training or wastes too much of the fixed 1M-step budget.

Each seed was evaluated over 50 episodes after training.

| Seed | Episodes | Mean Score | Median | Min | Best | Std Dev | Mean Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 492.10 | 545.00 | 335.00 | 605.00 | 119.87 | 862.96 |
| 2 | 50 | 453.20 | 350.00 | 215.00 | 780.00 | 217.98 | 771.66 |
| 3 | 50 | 579.40 | 550.00 | 465.00 | 695.00 | 85.49 | 1073.62 |
| 4 | 50 | 511.20 | 380.00 | 310.00 | 945.00 | 271.87 | 825.76 |
| 5 | 50 | 687.40 | 715.00 | 465.00 | 970.00 | 192.04 | 924.16 |

Across the 5 late-learning-start seeds:

| Metric | Value |
|---|---:|
| Seed mean of episode means | 544.66 |
| Median seed mean | 511.20 |
| Std dev across seed means | 82.25 |
| Worst seed mean | 453.20 |
| Best seed mean | 687.40 |
| Total evaluation episodes | 250 |

Late learning start underperformed baseline DQN and both completed exploration-schedule ablations. Under the current 1M-step budget, delaying learning appears to reduce useful training time more than it improves replay-buffer quality.

## Confidence Intervals

Confidence intervals are bootstrap 95% intervals over seed-level mean rewards, not over individual episodes. This treats each trained seed as the unit of replication and avoids overstating certainty from the 50 episodes generated by the same trained policy. The aggregate pipeline computes per-seed means first, then samples those seed means with replacement using a fixed RNG seed for deterministic reporting.

The intervals should be interpreted as uncertainty over the 5 observed seeds under this implementation and hardware/software setup. They are useful for comparing conditions in this project, but they are not a claim about all possible Atari training runs or about state-of-the-art performance.

## Final 5-Seed Comparison

This table is generated from the clean seeded result directories and matches `results/aggregate_summary.csv`. Confidence intervals are bootstrap 95% intervals over seed means.

| Agent | Seeds | Episodes | Mean of Seed Means | 95% CI | Median Seed Mean | Std Dev Across Seeds | Worst Seed | Best Seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN large buffer | 5 | 250 | 674.20 | [543.54, 832.54] | 610.70 | 163.84 | 507.70 | 957.70 |
| DQN | 5 | 250 | 628.94 | [533.14, 738.04] | 632.20 | 114.89 | 467.10 | 823.80 |
| DQN fast exploration | 5 | 250 | 620.62 | [527.04, 717.90] | 631.10 | 112.53 | 481.30 | 799.40 |
| DQN slow exploration | 5 | 250 | 613.04 | [514.88, 698.82] | 648.30 | 109.41 | 426.50 | 754.20 |
| DQN late learning start | 5 | 250 | 544.66 | [480.36, 618.96] | 511.20 | 82.25 | 453.20 | 687.40 |
| PPO | 5 | 250 | 283.80 | [272.36, 292.52] | 285.00 | 11.90 | 261.40 | 295.00 |
| Random | 5 | 250 | 156.96 | [151.00, 163.38] | 152.80 | 7.13 | 148.70 | 166.80 |

## Aggregate Output Check

`make rl-aggregate` completed and regenerated:

- `results/aggregate_summary.csv`
- `results/average_scores.png`
- `results/episode_scores.png`
- `results/reward_distribution.png`

The aggregate now uses the same seeded directory layout and protocol for all reported agents:

- `results/random/seed_*_scores.csv`
- `results/ppo/seed_*_scores.csv`
- `results/dqn/seed_*_scores.csv`
- `results/ablations/*/seed_*_scores.csv`

The legacy top-level `results/dqn_scores.csv` and `results/ppo_scores.csv` files were archived to `results/legacy_top_level/`. Aggregation also ignores unseeded top-level score files, so one-off legacy CSVs are not included in `results/aggregate_summary.csv`.

## Qualitative Video Analysis

Gameplay videos are used as a behavior check because raw score can hide policy style and failure mode. The project includes 5-seed grid videos for PPO, baseline DQN, and each DQN ablation in `videos/`.

Observed behavior:

- PPO policies often appear conservative. Several PPO seeds produce repeated narrow score bands, and the videos suggest policies that wait for invaders to move into a firing line rather than aggressively repositioning.
- Baseline DQN is more active and generally produces higher scores than PPO, but it has substantial seed variance. Seed 3 is especially strong by score, while seed 4 is much weaker.
- Large-buffer DQN produced the best mean result and a standout seed 2. The grid video is useful for checking whether that seed is genuinely clearing waves better or whether the aggregate is being pulled by a narrower behavior pattern that happened to score well.
- Fast- and slow-exploration DQN are close to baseline DQN. Their similar aggregate means imply the exact epsilon schedule mattered less than expected under this training budget.
- Late-learning-start DQN underperformed, consistent with the interpretation that too much of the 1M-step budget was spent before learning began.

The main behavior issue to investigate next is endgame pressure: several runs end because invaders descend too close. This motivates a future reward-shaping experiment that gives additional training reward for destroying invaders in the closest active row.

## Failure Modes

The strongest failure modes are experimental and behavioral:

- DQN variance is high. Large-buffer DQN is best on mean score but also has the widest across-seed spread, so its advantage should be treated as promising rather than definitive.
- PPO underperforms and shows repeated identical scores for multiple seeds. That may reflect a stable but weak policy, an evaluation-seed interaction, or a narrow behavior pattern that needs more qualitative inspection.
- Late-learning-start DQN reduced useful learning time under the fixed budget. The ablation did not support the hypothesis that more initial random replay would improve stability.
- The first aggregate iterations mixed seeded and legacy top-level score files. This was corrected by archiving the old PPO/DQN top-level CSVs and making aggregation ignore unseeded top-level files.
- Video review shows that score alone does not capture tactical behavior such as whether the agent proactively moves toward threats or waits for alignment.
- The experiment is local-compute constrained. More seeds, longer training, or stronger algorithms could change the ordering.

## Limitations

- All four planned DQN ablation runs are complete.
- The final aggregate now uses seeded result files only.
- PPO evaluation has repeated identical scores for several seeds, which should be inspected in gameplay videos or additional evaluation seeds after the full experiment finishes.
- The project does not tune PPO/DQN broadly; hyperparameters are controlled but not exhaustively searched.
- The study uses one Atari game and one main training budget, so conclusions should not be generalized to all Atari RL tasks.
- CI and linting are not yet implemented, so repository quality gates are not fully production-grade.

## Future Work

1. Inspect PPO videos and additional evaluation seeds to explain the repeated identical-score behavior.
2. Experiment with reward shaping that gives additional training reward for destroying Space Invaders in the closest active row.
3. Add CI for tests, config validation, and lightweight plot generation.
4. Add a lightweight qualitative scoring rubric for videos, such as movement rate, shot timing, and failure cause.
5. Compare against QR-DQN or another distributional/value-based method after the ablation study.
6. Publish model summaries, plots, and videos through release assets or external storage.
