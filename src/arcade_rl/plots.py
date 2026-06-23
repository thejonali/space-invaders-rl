from __future__ import annotations

from pathlib import Path

from arcade_rl.stats import load_seeded_score_files


def _load_score_files(results_dir: str | Path) -> pd.DataFrame:
    return load_seeded_score_files(results_dir)


def generate_plots(results_dir: str | Path = "results") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    df = _load_score_files(directory)
    outputs: list[Path] = []

    summary = df.groupby("agent", as_index=False)["total_reward"].mean()
    plt.figure(figsize=(8, 5))
    plt.bar(summary["agent"], summary["total_reward"])
    plt.title("Average Space Invaders Reward by Agent")
    plt.xlabel("Agent")
    plt.ylabel("Average Total Reward")
    plt.tight_layout()
    average_path = directory / "average_scores.png"
    plt.savefig(average_path, dpi=160)
    plt.close()
    outputs.append(average_path)

    plt.figure(figsize=(10, 5))
    for agent, agent_df in df.groupby("agent"):
        plt.plot(agent_df["episode"], agent_df["total_reward"], marker="o", label=agent)
    plt.title("Episode Rewards by Agent")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.tight_layout()
    episode_path = directory / "episode_scores.png"
    plt.savefig(episode_path, dpi=160)
    plt.close()
    outputs.append(episode_path)

    plt.figure(figsize=(8, 5))
    df.boxplot(column="total_reward", by="agent")
    plt.title("Reward Distribution by Agent")
    plt.suptitle("")
    plt.xlabel("Agent")
    plt.ylabel("Total Reward")
    plt.tight_layout()
    distribution_path = directory / "reward_distribution.png"
    plt.savefig(distribution_path, dpi=160)
    plt.close()
    outputs.append(distribution_path)

    return outputs
