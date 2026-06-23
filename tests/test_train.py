from arcade_rl.train import cleanup_checkpoint_dir


def test_cleanup_checkpoint_dir_keeps_first_and_latest_model_checkpoint(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    keep_names = {
        "dqn_space_invaders_50000_steps.zip",
        "dqn_space_invaders_200000_steps.zip",
    }
    delete_names = {
        "dqn_space_invaders_100000_steps.zip",
        "dqn_space_invaders_150000_steps.zip",
    }
    for name in keep_names | delete_names:
        (checkpoint_dir / name).write_text("checkpoint", encoding="utf-8")

    deleted = cleanup_checkpoint_dir(
        checkpoint_dir,
        name_prefix="dqn_space_invaders",
        keep_first=True,
        keep_last=1,
    )

    assert {path.name for path in deleted} == delete_names
    assert {path.name for path in checkpoint_dir.iterdir()} == keep_names


def test_cleanup_checkpoint_dir_removes_replay_buffers_when_disabled(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    names = {
        "dqn_space_invaders_50000_steps.zip",
        "dqn_space_invaders_100000_steps.zip",
        "dqn_space_invaders_replay_buffer_50000_steps.pkl",
        "dqn_space_invaders_replay_buffer_100000_steps.pkl",
    }
    for name in names:
        (checkpoint_dir / name).write_text("checkpoint", encoding="utf-8")

    cleanup_checkpoint_dir(
        checkpoint_dir,
        name_prefix="dqn_space_invaders",
        keep_first=True,
        keep_last=1,
        keep_replay_buffers=False,
    )

    assert {path.name for path in checkpoint_dir.iterdir()} == {
        "dqn_space_invaders_50000_steps.zip",
        "dqn_space_invaders_100000_steps.zip",
    }
