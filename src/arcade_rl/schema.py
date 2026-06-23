from __future__ import annotations

from typing import Any


def validate_config(config: dict[str, Any], command: str) -> None:
    algorithm = str(config.get("algorithm", "")).lower()
    _require(config, ["algorithm", "env_id", "seed"])

    if command == "baseline":
        _require(config, ["episodes", "output_path", "summary_path"])
        _positive_int(config, "episodes")
        return

    if command == "train":
        _require(config, ["total_timesteps", "model_dir", "policy"])
        _positive_int(config, "total_timesteps")
        _positive_int(config, "n_envs")
        _positive_int(config, "frame_stack")
        _positive_int(config, "wrapper_frame_skip")
        if algorithm not in {"ppo", "dqn"}:
            raise ValueError(f"Unsupported training algorithm: {algorithm}")
        if algorithm == "dqn":
            _validate_dqn_config(config)
        return

    if command == "evaluate":
        _require(config, ["episodes", "output_path", "summary_path", "policy"])
        _positive_int(config, "episodes")
        _positive_int(config, "frame_stack")
        _positive_int(config, "wrapper_frame_skip")
        if algorithm not in {"ppo", "dqn"}:
            raise ValueError(f"Unsupported evaluation algorithm: {algorithm}")
        return

    raise ValueError(f"Unsupported config validation command: {command}")


def _validate_dqn_config(config: dict[str, Any]) -> None:
    _positive_int(config, "buffer_size")
    _positive_int(config, "learning_starts", allow_zero=True)
    _positive_int(config, "batch_size")
    _positive_int(config, "train_freq")
    _positive_int(config, "target_update_interval")
    _positive_int(config, "gradient_steps")

    if int(config["buffer_size"]) < int(config["batch_size"]):
        raise ValueError("DQN buffer_size must be greater than or equal to batch_size")

    for key in ("exploration_fraction", "exploration_initial_eps", "exploration_final_eps"):
        value = float(config.get(key, 0.0))
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{key} must be between 0 and 1")


def _require(config: dict[str, Any], keys: list[str]) -> None:
    missing = [key for key in keys if key not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")


def _positive_int(config: dict[str, Any], key: str, allow_zero: bool = False) -> None:
    if key not in config:
        return
    value = int(config[key])
    minimum = 0 if allow_zero else 1
    if value < minimum:
        comparator = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be a {comparator} integer")
