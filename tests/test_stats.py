import pandas as pd

from arcade_rl.stats import aggregate_results
from arcade_rl.stats import bootstrap_mean_ci
from arcade_rl.stats import load_seeded_score_files
from arcade_rl.stats import summarize_by_agent
from arcade_rl.stats import summarize_by_seed


def test_bootstrap_mean_ci_is_deterministic_with_seed():
    first = bootstrap_mean_ci([1, 2, 3, 4], n_bootstrap=100, seed=123)
    second = bootstrap_mean_ci([1, 2, 3, 4], n_bootstrap=100, seed=123)

    assert first == second
    assert first[0] <= first[1]


def test_load_seeded_score_files_infers_agent_and_seed(tmp_path):
    score_dir = tmp_path / "results" / "ablations" / "dqn_fast_exploration"
    score_dir.mkdir(parents=True)
    (score_dir / "seed_2_scores.csv").write_text(
        "episode,total_reward,steps\n1,10,100\n2,20,120\n",
        encoding="utf-8",
    )

    df = load_seeded_score_files(tmp_path / "results")

    assert set(df["agent"]) == {"dqn_fast_exploration"}
    assert set(df["seed"]) == {2}
    assert list(df["total_reward"]) == [10, 20]


def test_load_seeded_score_files_ignores_unseeded_top_level_files(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "dqn_scores.csv").write_text(
        "episode,total_reward,steps\n1,999,100\n",
        encoding="utf-8",
    )
    seeded_path = results_dir / "dqn" / "seed_1_scores.csv"
    seeded_path.parent.mkdir()
    seeded_path.write_text(
        "episode,total_reward,steps\n1,100,100\n",
        encoding="utf-8",
    )

    df = load_seeded_score_files(results_dir)

    assert set(df["agent"]) == {"dqn"}
    assert set(df["seed"]) == {1}
    assert list(df["total_reward"]) == [100]


def test_aggregate_results_writes_agent_summary(tmp_path):
    results_dir = tmp_path / "results"
    for seed, reward in [(1, 100), (2, 200)]:
        path = results_dir / "dqn" / f"seed_{seed}_scores.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"episode,total_reward,steps\n1,{reward},100\n2,{reward + 10},120\n",
            encoding="utf-8",
        )

    output = tmp_path / "summary.csv"
    aggregate_results(results_dir, output)

    summary = pd.read_csv(output)
    assert list(summary["agent"]) == ["dqn"]
    assert summary.loc[0, "seeds"] == 2
    assert summary.loc[0, "episodes"] == 4


def test_summarize_by_seed_and_agent():
    df = pd.DataFrame(
        [
            {"agent": "dqn", "seed": 1, "total_reward": 10.0, "steps": 100},
            {"agent": "dqn", "seed": 1, "total_reward": 20.0, "steps": 120},
            {"agent": "dqn", "seed": 2, "total_reward": 30.0, "steps": 140},
            {"agent": "dqn", "seed": 2, "total_reward": 40.0, "steps": 160},
        ]
    )

    per_seed = summarize_by_seed(df)
    summary = summarize_by_agent(per_seed)

    assert list(per_seed["reward_mean"]) == [15.0, 35.0]
    assert summary.loc[0, "agent"] == "dqn"
    assert summary.loc[0, "seed_reward_mean"] == 25.0
