from arcade_rl.schema import validate_config


def test_validate_config_accepts_dqn_train_config():
    validate_config(
        {
            "algorithm": "dqn",
            "env_id": "ALE/SpaceInvaders-v5",
            "seed": 1,
            "total_timesteps": 1000,
            "model_dir": "models/dqn",
            "policy": "CnnPolicy",
            "n_envs": 1,
            "frame_stack": 4,
            "wrapper_frame_skip": 4,
            "buffer_size": 1000,
            "learning_starts": 100,
            "batch_size": 32,
            "train_freq": 4,
            "target_update_interval": 250,
            "gradient_steps": 1,
            "exploration_fraction": 0.1,
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.05,
        },
        "train",
    )


def test_validate_config_rejects_invalid_dqn_buffer_size():
    try:
        validate_config(
            {
                "algorithm": "dqn",
                "env_id": "ALE/SpaceInvaders-v5",
                "seed": 1,
                "total_timesteps": 1000,
                "model_dir": "models/dqn",
                "policy": "CnnPolicy",
                "n_envs": 1,
                "frame_stack": 4,
                "wrapper_frame_skip": 4,
                "buffer_size": 16,
                "batch_size": 32,
            },
            "train",
        )
    except ValueError as exc:
        assert "buffer_size" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
