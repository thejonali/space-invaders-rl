.PHONY: test env-check baseline smoke seed-smoke train-ppo-smoke train-dqn-smoke train-ppo-pilot train-dqn-pilot train-ppo train-dqn eval-ppo eval-dqn evaluate-all aggregate plots record-ppo rl-random-5 rl-ppo-5 rl-dqn-5 rl-dqn-fast-exploration-5 rl-dqn-slow-exploration-5 rl-dqn-large-buffer-5 rl-dqn-late-learning-start-5 rl-dqn-ablations-5 rl-aggregate rl-experiment ci

PYTHON ?= uv run python
PYTEST ?= uv run pytest
SEEDS := 1 2 3 4 5
SMOKE_STEPS := 1000
SMOKE_EPISODES := 2
EVAL_EPISODES := 50

test:
	$(PYTEST) -q

ci:
	$(PYTEST) -q

env-check:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli env-check

baseline:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli baseline --config configs/random.yaml

smoke: test env-check train-ppo-smoke train-dqn-smoke

train-ppo-smoke:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ppo_smoke.yaml

train-dqn-smoke:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/dqn_smoke.yaml

train-ppo-pilot:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ppo_pilot.yaml

train-dqn-pilot:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/dqn_pilot.yaml

train-ppo:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ppo.yaml

train-dqn:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/dqn.yaml

eval-ppo:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ppo.yaml --model models/ppo/final.zip

eval-dqn:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/dqn.yaml --model models/dqn/final.zip

evaluate-all: baseline eval-ppo eval-dqn

aggregate:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli aggregate --results-dir results --output results/aggregate_summary.csv

plots:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli plot --results-dir results

record-ppo:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli record --config configs/ppo.yaml --model models/ppo/final.zip --video-dir videos --render-scale 6

rl-random-5:
	@for seed in $(SEEDS); do \
		eval_seed=$$((1000 + $$seed)); \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli baseline --config configs/random.yaml --seed $$seed --eval-seed $$eval_seed --run-name random_seed_$$seed --episodes $(EVAL_EPISODES) --output-path results/random/seed_$${seed}_scores.csv --summary-path results/random/seed_$${seed}_summary.json || exit 1; \
	done

seed-smoke:
	$(PYTEST) -q
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ppo_smoke.yaml --seed 1 --eval-seed 1001 --run-name ppo_smoke_seed_1 --model-dir models/smoke/ppo_seed_1 --tensorboard-log tensorboard/smoke/ppo_seed_1 --timesteps $(SMOKE_STEPS)
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ppo_smoke.yaml --model models/smoke/ppo_seed_1/final.zip --seed 1 --eval-seed 1001 --run-name ppo_smoke_seed_1 --episodes $(SMOKE_EPISODES) --output-path results/smoke/ppo_seed_1_scores.csv --summary-path results/smoke/ppo_seed_1_summary.json
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/dqn_smoke.yaml --seed 1 --eval-seed 1001 --run-name dqn_smoke_seed_1 --model-dir models/smoke/dqn_seed_1 --tensorboard-log tensorboard/smoke/dqn_seed_1 --timesteps $(SMOKE_STEPS)
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/dqn_smoke.yaml --model models/smoke/dqn_seed_1/final.zip --seed 1 --eval-seed 1001 --run-name dqn_smoke_seed_1 --episodes $(SMOKE_EPISODES) --output-path results/smoke/dqn_seed_1_scores.csv --summary-path results/smoke/dqn_seed_1_summary.json
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/smoke/dqn_fast_exploration_smoke.yaml --seed 1 --eval-seed 1001 --run-name dqn_fast_exploration_smoke_seed_1 --model-dir models/smoke/dqn_fast_exploration_seed_1 --tensorboard-log tensorboard/smoke/dqn_fast_exploration_seed_1 --timesteps $(SMOKE_STEPS)
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/smoke/dqn_fast_exploration_smoke.yaml --model models/smoke/dqn_fast_exploration_seed_1/final.zip --seed 1 --eval-seed 1001 --run-name dqn_fast_exploration_smoke_seed_1 --episodes $(SMOKE_EPISODES) --output-path results/smoke/dqn_fast_exploration_seed_1_scores.csv --summary-path results/smoke/dqn_fast_exploration_seed_1_summary.json
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/smoke/dqn_slow_exploration_smoke.yaml --seed 1 --eval-seed 1001 --run-name dqn_slow_exploration_smoke_seed_1 --model-dir models/smoke/dqn_slow_exploration_seed_1 --tensorboard-log tensorboard/smoke/dqn_slow_exploration_seed_1 --timesteps $(SMOKE_STEPS)
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/smoke/dqn_slow_exploration_smoke.yaml --model models/smoke/dqn_slow_exploration_seed_1/final.zip --seed 1 --eval-seed 1001 --run-name dqn_slow_exploration_smoke_seed_1 --episodes $(SMOKE_EPISODES) --output-path results/smoke/dqn_slow_exploration_seed_1_scores.csv --summary-path results/smoke/dqn_slow_exploration_seed_1_summary.json
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/smoke/dqn_large_buffer_smoke.yaml --seed 1 --eval-seed 1001 --run-name dqn_large_buffer_smoke_seed_1 --model-dir models/smoke/dqn_large_buffer_seed_1 --tensorboard-log tensorboard/smoke/dqn_large_buffer_seed_1 --timesteps $(SMOKE_STEPS)
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/smoke/dqn_large_buffer_smoke.yaml --model models/smoke/dqn_large_buffer_seed_1/final.zip --seed 1 --eval-seed 1001 --run-name dqn_large_buffer_smoke_seed_1 --episodes $(SMOKE_EPISODES) --output-path results/smoke/dqn_large_buffer_seed_1_scores.csv --summary-path results/smoke/dqn_large_buffer_seed_1_summary.json
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/smoke/dqn_late_learning_start_smoke.yaml --seed 1 --eval-seed 1001 --run-name dqn_late_learning_start_smoke_seed_1 --model-dir models/smoke/dqn_late_learning_start_seed_1 --tensorboard-log tensorboard/smoke/dqn_late_learning_start_seed_1 --timesteps $(SMOKE_STEPS)
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/smoke/dqn_late_learning_start_smoke.yaml --model models/smoke/dqn_late_learning_start_seed_1/final.zip --seed 1 --eval-seed 1001 --run-name dqn_late_learning_start_smoke_seed_1 --episodes $(SMOKE_EPISODES) --output-path results/smoke/dqn_late_learning_start_seed_1_scores.csv --summary-path results/smoke/dqn_late_learning_start_seed_1_summary.json
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli aggregate --results-dir results/smoke --output results/smoke/aggregate_summary.csv

rl-ppo-5:
	@for seed in $(SEEDS); do \
		eval_seed=$$((1000 + $$seed)); \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ppo.yaml --seed $$seed --eval-seed $$eval_seed --run-name ppo_seed_$$seed --model-dir models/ppo/seed_$$seed --tensorboard-log tensorboard/ppo/seed_$$seed || exit 1; \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ppo.yaml --model models/ppo/seed_$$seed/final.zip --seed $$seed --eval-seed $$eval_seed --run-name ppo_seed_$$seed --episodes $(EVAL_EPISODES) --output-path results/ppo/seed_$${seed}_scores.csv --summary-path results/ppo/seed_$${seed}_summary.json || exit 1; \
	done

rl-dqn-5:
	@for seed in $(SEEDS); do \
		eval_seed=$$((1000 + $$seed)); \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/dqn.yaml --seed $$seed --eval-seed $$eval_seed --run-name dqn_seed_$$seed --model-dir models/dqn/seed_$$seed --tensorboard-log tensorboard/dqn/seed_$$seed || exit 1; \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/dqn.yaml --model models/dqn/seed_$$seed/final.zip --seed $$seed --eval-seed $$eval_seed --run-name dqn_seed_$$seed --episodes $(EVAL_EPISODES) --output-path results/dqn/seed_$${seed}_scores.csv --summary-path results/dqn/seed_$${seed}_summary.json || exit 1; \
	done

rl-dqn-fast-exploration-5:
	@condition=dqn_fast_exploration; \
	for seed in $(SEEDS); do \
		eval_seed=$$((1000 + $$seed)); \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/$${condition}.yaml --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --model-dir models/ablations/$${condition}/seed_$$seed --tensorboard-log tensorboard/ablations/$${condition}/seed_$$seed || exit 1; \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/$${condition}.yaml --model models/ablations/$${condition}/seed_$$seed/final.zip --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --episodes $(EVAL_EPISODES) --output-path results/ablations/$${condition}/seed_$${seed}_scores.csv --summary-path results/ablations/$${condition}/seed_$${seed}_summary.json || exit 1; \
	done

rl-dqn-slow-exploration-5:
	@condition=dqn_slow_exploration; \
	for seed in $(SEEDS); do \
		eval_seed=$$((1000 + $$seed)); \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/$${condition}.yaml --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --model-dir models/ablations/$${condition}/seed_$$seed --tensorboard-log tensorboard/ablations/$${condition}/seed_$$seed || exit 1; \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/$${condition}.yaml --model models/ablations/$${condition}/seed_$$seed/final.zip --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --episodes $(EVAL_EPISODES) --output-path results/ablations/$${condition}/seed_$${seed}_scores.csv --summary-path results/ablations/$${condition}/seed_$${seed}_summary.json || exit 1; \
	done

rl-dqn-large-buffer-5:
	@condition=dqn_large_buffer; \
	for seed in $(SEEDS); do \
		eval_seed=$$((1000 + $$seed)); \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/$${condition}.yaml --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --model-dir models/ablations/$${condition}/seed_$$seed --tensorboard-log tensorboard/ablations/$${condition}/seed_$$seed || exit 1; \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/$${condition}.yaml --model models/ablations/$${condition}/seed_$$seed/final.zip --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --episodes $(EVAL_EPISODES) --output-path results/ablations/$${condition}/seed_$${seed}_scores.csv --summary-path results/ablations/$${condition}/seed_$${seed}_summary.json || exit 1; \
	done

rl-dqn-late-learning-start-5:
	@condition=dqn_late_learning_start; \
	for seed in $(SEEDS); do \
		eval_seed=$$((1000 + $$seed)); \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli train --config configs/ablations/$${condition}.yaml --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --model-dir models/ablations/$${condition}/seed_$$seed --tensorboard-log tensorboard/ablations/$${condition}/seed_$$seed || exit 1; \
		PYTHONPATH=src $(PYTHON) -m arcade_rl.cli evaluate --config configs/ablations/$${condition}.yaml --model models/ablations/$${condition}/seed_$$seed/final.zip --seed $$seed --eval-seed $$eval_seed --run-name $${condition}_seed_$$seed --episodes $(EVAL_EPISODES) --output-path results/ablations/$${condition}/seed_$${seed}_scores.csv --summary-path results/ablations/$${condition}/seed_$${seed}_summary.json || exit 1; \
	done

rl-dqn-ablations-5: rl-dqn-fast-exploration-5 rl-dqn-slow-exploration-5 rl-dqn-large-buffer-5 rl-dqn-late-learning-start-5

rl-aggregate:
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli aggregate --results-dir results --output results/aggregate_summary.csv
	PYTHONPATH=src $(PYTHON) -m arcade_rl.cli plot --results-dir results

rl-experiment: seed-smoke rl-random-5 rl-ppo-5 rl-dqn-5 rl-dqn-ablations-5 rl-aggregate
