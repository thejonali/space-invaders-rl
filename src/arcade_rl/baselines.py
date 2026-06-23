from __future__ import annotations

from typing import Any

import pandas as pd

from arcade_rl.envs import make_evaluation_env
from arcade_rl.manifest import write_run_manifest
from arcade_rl.metrics import save_episode_results, save_summary, summarize_episodes


def run_random_baseline(config: dict[str, Any]) -> pd.DataFrame:
    episodes = int(config.get("episodes", 20))
    env = make_evaluation_env(config)
    env.action_space.seed(int(config.get("seed", 42)))
    results = []

    for episode in range(1, episodes + 1):
        _obs = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = [env.action_space.sample()]
            _obs, reward, dones, _info = env.step(action)
            total_reward += float(reward[0])
            steps += 1
            done = bool(dones[0])

        results.append(
            {
                "episode": episode,
                "total_reward": total_reward,
                "steps": steps,
            }
        )

    env.close()
    return pd.DataFrame(results)


def run_and_save_random_baseline(config: dict[str, Any]) -> dict[str, Any]:
    df = run_random_baseline(config)
    save_episode_results(df, config.get("output_path", "results/random_scores.csv"))
    summary = summarize_episodes(df, agent=config.get("run_name", "random"))
    save_summary(summary, config.get("summary_path", "results/random_summary.json"))
    manifest_path = write_run_manifest(config, "baseline", summary)
    summary["manifest_path"] = str(manifest_path)
    return summary
