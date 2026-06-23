from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def bootstrap_mean_ci(
    values,
    confidence: float = 0.95,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        raise ValueError("Cannot bootstrap an empty value set")

    rng = np.random.default_rng(seed)
    sample_indices = rng.integers(0, data.size, size=(int(n_bootstrap), data.size))
    sample_means = data[sample_indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower = float(np.quantile(sample_means, alpha))
    upper = float(np.quantile(sample_means, 1.0 - alpha))
    return lower, upper


def load_seeded_score_files(results_dir: str | Path) -> pd.DataFrame:
    directory = Path(results_dir)
    frames = []

    for path in sorted(directory.rglob("*_scores.csv")):
        if "smoke" in path.relative_to(directory).parts:
            continue
        df = pd.read_csv(path)
        metadata = _score_file_metadata(path, directory)
        if metadata["seed"] == "unknown":
            continue
        for key, value in metadata.items():
            df[key] = value
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No *_scores.csv files found in {directory}")

    return pd.concat(frames, ignore_index=True)


def aggregate_results(results_dir: str | Path = "results", output: str | Path = "results/aggregate_summary.csv") -> Path:
    df = load_seeded_score_files(results_dir)
    per_seed = summarize_by_seed(df)
    summary = summarize_by_agent(per_seed)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return output_path


def summarize_by_seed(df: pd.DataFrame) -> pd.DataFrame:
    required = {"agent", "seed", "total_reward", "steps"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required aggregate columns: {sorted(missing)}")

    grouped = df.groupby(["agent", "seed"], dropna=False)
    return grouped.agg(
        episodes=("total_reward", "size"),
        reward_mean=("total_reward", "mean"),
        reward_median=("total_reward", "median"),
        reward_std=("total_reward", lambda series: float(series.std(ddof=0))),
        reward_min=("total_reward", "min"),
        reward_max=("total_reward", "max"),
        steps_mean=("steps", "mean"),
    ).reset_index()


def summarize_by_agent(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for agent, agent_df in per_seed.groupby("agent", dropna=False):
        seed_means = agent_df["reward_mean"].to_numpy(dtype=float)
        ci_low, ci_high = bootstrap_mean_ci(seed_means, seed=42)
        rows.append(
            {
                "agent": agent,
                "seeds": int(agent_df["seed"].nunique(dropna=False)),
                "episodes": int(agent_df["episodes"].sum()),
                "seed_reward_mean": float(seed_means.mean()),
                "seed_reward_median": float(np.median(seed_means)),
                "seed_reward_std": float(seed_means.std(ddof=0)),
                "reward_mean_ci95_low": ci_low,
                "reward_mean_ci95_high": ci_high,
                "best_seed_mean": float(seed_means.max()),
                "worst_seed_mean": float(seed_means.min()),
                "steps_mean": float(agent_df["steps_mean"].mean()),
            }
        )

    return pd.DataFrame(rows).sort_values("seed_reward_mean", ascending=False)


def _score_file_metadata(path: Path, root: Path) -> dict[str, Any]:
    relative = path.relative_to(root)
    parts = relative.parts
    stem = path.stem.removesuffix("_scores")

    seed = _infer_seed(parts, stem)
    agent = _infer_agent(parts, stem)
    return {"agent": agent, "seed": seed, "source_path": str(path)}


def _infer_seed(parts: tuple[str, ...], stem: str) -> int | str:
    for item in reversed((*parts, stem)):
        match = re.search(r"seed[_-]?(\d+)", item)
        if match:
            return int(match.group(1))
    return "unknown"


def _infer_agent(parts: tuple[str, ...], stem: str) -> str:
    if len(parts) >= 3 and parts[0] == "ablations":
        return parts[1]
    if len(parts) >= 2:
        return parts[0]
    return re.sub(r"_?seed[_-]?\d+$", "", stem).removesuffix("_scores")
