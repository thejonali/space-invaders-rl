from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


EPISODE_COLUMNS = ["episode", "total_reward", "steps"]


def summarize_episodes(df: pd.DataFrame, agent: str | None = None) -> dict[str, Any]:
    missing = [column for column in EPISODE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required episode columns: {missing}")

    rewards = df["total_reward"]
    steps = df["steps"]
    summary: dict[str, Any] = {
        "episodes": int(len(df)),
        "reward_mean": float(rewards.mean()),
        "reward_median": float(rewards.median()),
        "reward_std": float(rewards.std(ddof=0)),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
        "steps_mean": float(steps.mean()),
        "steps_median": float(steps.median()),
        "steps_min": int(steps.min()),
        "steps_max": int(steps.max()),
    }

    if agent:
        summary["agent"] = agent

    return summary


def save_summary(summary: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
        file.write("\n")


def save_episode_results(df: pd.DataFrame, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
