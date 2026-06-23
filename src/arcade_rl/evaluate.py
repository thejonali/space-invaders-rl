from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from arcade_rl.envs import make_evaluation_env
from arcade_rl.manifest import write_run_manifest
from arcade_rl.metrics import save_episode_results, save_summary, summarize_episodes


def _load_model(config: dict[str, Any], model_path: str | Path, env):
    algorithm = str(config["algorithm"]).lower()

    if algorithm == "ppo":
        from stable_baselines3 import PPO

        return PPO.load(str(model_path), env=env)

    if algorithm == "dqn":
        from stable_baselines3 import DQN

        return DQN.load(str(model_path), env=env)

    raise ValueError(f"Unsupported evaluation algorithm: {algorithm}")


def evaluate_agent(config: dict[str, Any], model_path: str | Path) -> pd.DataFrame:
    env = make_evaluation_env(config)
    model = _load_model(config, model_path, env)
    episodes = int(config.get("episodes", 20))
    results = []

    for episode in range(1, episodes + 1):
        obs = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, done, _info = env.step(action)
            total_reward += float(reward[0])
            steps += 1

        results.append(
            {
                "episode": episode,
                "total_reward": total_reward,
                "steps": steps,
            }
        )

    env.close()
    return pd.DataFrame(results)


def evaluate_and_save(config: dict[str, Any], model_path: str | Path) -> dict[str, Any]:
    df = evaluate_agent(config, model_path)
    save_episode_results(df, config.get("output_path", f"results/{config['algorithm']}_scores.csv"))
    summary = summarize_episodes(df, agent=config.get("run_name", config["algorithm"]))
    summary["model_path"] = str(model_path)
    save_summary(summary, config.get("summary_path", f"results/{config['algorithm']}_summary.json"))
    manifest_path = write_run_manifest(config, "evaluate", summary)
    summary["manifest_path"] = str(manifest_path)
    return summary
