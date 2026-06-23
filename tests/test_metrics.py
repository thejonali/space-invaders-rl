import pandas as pd

from arcade_rl.metrics import summarize_episodes


def test_summarize_episodes_reports_reward_and_step_stats():
    df = pd.DataFrame(
        [
            {"episode": 1, "total_reward": 10.0, "steps": 100},
            {"episode": 2, "total_reward": 20.0, "steps": 120},
            {"episode": 3, "total_reward": 30.0, "steps": 140},
        ]
    )

    summary = summarize_episodes(df, agent="test_agent")

    assert summary["agent"] == "test_agent"
    assert summary["episodes"] == 3
    assert summary["reward_mean"] == 20.0
    assert summary["reward_median"] == 20.0
    assert summary["reward_min"] == 10.0
    assert summary["reward_max"] == 30.0
    assert summary["steps_mean"] == 120.0
    assert summary["steps_median"] == 120.0


def test_summarize_episodes_requires_standard_schema():
    df = pd.DataFrame([{"episode": 1, "score": 10.0}])

    try:
        summarize_episodes(df)
    except ValueError as exc:
        assert "Missing required episode columns" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid result schema")
