from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from arcade_rl.config import ensure_dir
from arcade_rl.envs import make_training_env
from arcade_rl.manifest import write_run_manifest


def _build_model(config: dict[str, Any], env):
    algorithm = str(config["algorithm"]).lower()
    policy = config.get("policy", "CnnPolicy")
    resume_from = config.get("resume_from")

    if resume_from:
        if algorithm == "ppo":
            from stable_baselines3 import PPO

            return PPO.load(str(resume_from), env=env, tensorboard_log=config.get("tensorboard_log"))

        if algorithm == "dqn":
            from stable_baselines3 import DQN

            return DQN.load(str(resume_from), env=env, tensorboard_log=config.get("tensorboard_log"))

        raise ValueError(f"Unsupported resume algorithm: {algorithm}")

    if algorithm == "ppo":
        from stable_baselines3 import PPO

        kwargs = {
            "learning_rate": config.get("learning_rate", 0.00025),
            "n_steps": int(config.get("n_steps", 128)),
            "batch_size": int(config.get("batch_size", 256)),
            "n_epochs": int(config.get("n_epochs", 4)),
            "gamma": float(config.get("gamma", 0.99)),
            "clip_range": config.get("clip_range", 0.1),
        }
        if "device" in config:
            kwargs["device"] = config["device"]
        return PPO(
            policy,
            env,
            verbose=1,
            tensorboard_log=config.get("tensorboard_log"),
            seed=int(config.get("seed", 42)),
            **kwargs,
        )

    if algorithm == "dqn":
        from stable_baselines3 import DQN

        kwargs = {
            "learning_rate": config.get("learning_rate", 0.0001),
            "buffer_size": int(config.get("buffer_size", 100_000)),
            "learning_starts": int(config.get("learning_starts", 50_000)),
            "batch_size": int(config.get("batch_size", 32)),
            "gamma": float(config.get("gamma", 0.99)),
            "train_freq": int(config.get("train_freq", 4)),
            "target_update_interval": int(config.get("target_update_interval", 1000)),
            "exploration_fraction": float(config.get("exploration_fraction", 0.1)),
            "exploration_initial_eps": float(config.get("exploration_initial_eps", 1.0)),
            "exploration_final_eps": float(config.get("exploration_final_eps", 0.05)),
            "gradient_steps": int(config.get("gradient_steps", 1)),
        }
        if "device" in config:
            kwargs["device"] = config["device"]
        return DQN(
            policy,
            env,
            verbose=1,
            tensorboard_log=config.get("tensorboard_log"),
            seed=int(config.get("seed", 42)),
            **kwargs,
        )

    raise ValueError(f"Unsupported training algorithm: {algorithm}")


def train_agent(config: dict[str, Any]) -> dict[str, Any]:
    model_dir = ensure_dir(config.get("model_dir", f"models/{config['algorithm']}"))
    env = make_training_env(config)
    model = _build_model(config, env)
    callback = _build_checkpoint_callback(config, model_dir)

    started = time.time()
    total_timesteps = int(config.get("total_timesteps", 1_000_000))
    model.learn(
        total_timesteps=total_timesteps,
        tb_log_name=config.get("run_name"),
        callback=callback,
        reset_num_timesteps=not bool(config.get("resume_from")),
    )
    elapsed_seconds = time.time() - started

    model_path = model_dir / "final"
    model.save(str(model_path))
    env.close()

    metadata = {
        "algorithm": config["algorithm"],
        "env_id": config["env_id"],
        "seed": int(config.get("seed", 42)),
        "total_timesteps": total_timesteps,
        "model_num_timesteps": int(getattr(model, "num_timesteps", total_timesteps)),
        "elapsed_seconds": elapsed_seconds,
        "model_path": f"{model_path}.zip",
        "config_path": config.get("config_path"),
        "resume_from": config.get("resume_from"),
    }
    metadata_path = Path(model_dir) / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)
        file.write("\n")

    manifest_path = write_run_manifest(config, "train", metadata)
    metadata["manifest_path"] = str(manifest_path)

    return metadata


def _build_checkpoint_callback(config: dict[str, Any], model_dir: Path):
    checkpoint_freq = int(config.get("checkpoint_freq", 0) or 0)
    if checkpoint_freq <= 0:
        return None

    checkpoint_dir = model_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, int(config.get("n_envs", 1)))
    save_freq = max(1, checkpoint_freq // n_envs)
    name_prefix = str(config.get("run_name", config["algorithm"]))

    if bool(config.get("cleanup_checkpoints", True)):
        cleanup_checkpoint_dir(
            checkpoint_dir,
            name_prefix=name_prefix,
            keep_first=bool(config.get("keep_first_checkpoint", True)),
            keep_last=int(config.get("keep_last_checkpoints", 1)),
            keep_replay_buffers=bool(config.get("save_replay_buffer", False)),
            keep_vecnormalize=False,
        )

    return _make_retained_checkpoint_callback(
        save_freq=save_freq,
        save_path=checkpoint_dir,
        name_prefix=name_prefix,
        save_replay_buffer=bool(config.get("save_replay_buffer", False)),
        save_vecnormalize=False,
        cleanup_checkpoints=bool(config.get("cleanup_checkpoints", True)),
        keep_first_checkpoint=bool(config.get("keep_first_checkpoint", True)),
        keep_last_checkpoints=int(config.get("keep_last_checkpoints", 1)),
    )


def _make_retained_checkpoint_callback(
    save_freq: int,
    save_path: Path,
    name_prefix: str,
    save_replay_buffer: bool = False,
    save_vecnormalize: bool = False,
    cleanup_checkpoints: bool = True,
    keep_first_checkpoint: bool = True,
    keep_last_checkpoints: int = 1,
):
    from stable_baselines3.common.callbacks import BaseCallback

    class RetainedCheckpointCallback(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.save_freq = max(1, int(save_freq))
            self.save_path = Path(save_path)
            self.name_prefix = name_prefix
            self.save_replay_buffer = save_replay_buffer
            self.save_vecnormalize = save_vecnormalize
            self.cleanup_checkpoints = cleanup_checkpoints
            self.keep_first_checkpoint = keep_first_checkpoint
            self.keep_last_checkpoints = max(0, int(keep_last_checkpoints))

        def _on_step(self) -> bool:
            if self.n_calls % self.save_freq != 0:
                return True

            self.save_path.mkdir(parents=True, exist_ok=True)
            checkpoint_path = self.save_path / f"{self.name_prefix}_{self.num_timesteps}_steps.zip"
            self.model.save(str(checkpoint_path))

            if self.save_replay_buffer and hasattr(self.model, "save_replay_buffer"):
                replay_path = (
                    self.save_path
                    / f"{self.name_prefix}_replay_buffer_{self.num_timesteps}_steps.pkl"
                )
                self.model.save_replay_buffer(str(replay_path))

            if self.save_vecnormalize and self.model.get_vec_normalize_env() is not None:
                vecnormalize_path = (
                    self.save_path
                    / f"{self.name_prefix}_vecnormalize_{self.num_timesteps}_steps.pkl"
                )
                self.model.get_vec_normalize_env().save(str(vecnormalize_path))

            if self.cleanup_checkpoints:
                cleanup_checkpoint_dir(
                    self.save_path,
                    name_prefix=self.name_prefix,
                    keep_first=self.keep_first_checkpoint,
                    keep_last=self.keep_last_checkpoints,
                    keep_replay_buffers=self.save_replay_buffer,
                    keep_vecnormalize=self.save_vecnormalize,
                )

            return True

    return RetainedCheckpointCallback()


def cleanup_checkpoint_dir(
    checkpoint_dir: str | Path,
    name_prefix: str,
    keep_first: bool = True,
    keep_last: int = 1,
    keep_replay_buffers: bool = False,
    keep_vecnormalize: bool = False,
) -> list[Path]:
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return []

    model_pattern = re.compile(rf"^{re.escape(name_prefix)}_(\d+)_steps\.zip$")
    sidecar_pattern = re.compile(
        rf"^{re.escape(name_prefix)}_(replay_buffer|vecnormalize)_(\d+)_steps\.(pkl|zip)$"
    )

    model_checkpoints: list[tuple[int, Path]] = []
    sidecars: list[tuple[str, int, Path]] = []
    for path in checkpoint_dir.iterdir():
        if not path.is_file():
            continue

        if model_match := model_pattern.match(path.name):
            model_checkpoints.append((int(model_match.group(1)), path))
            continue

        if sidecar_match := sidecar_pattern.match(path.name):
            sidecars.append((sidecar_match.group(1), int(sidecar_match.group(2)), path))

    model_checkpoints.sort(key=lambda item: item[0])
    keep_steps: set[int] = set()
    if keep_first and model_checkpoints:
        keep_steps.add(model_checkpoints[0][0])
    if keep_last > 0:
        keep_steps.update(step for step, _path in model_checkpoints[-keep_last:])

    deleted: list[Path] = []
    for step, path in model_checkpoints:
        if step not in keep_steps:
            path.unlink()
            deleted.append(path)

    for kind, step, path in sidecars:
        should_keep_kind = (
            (kind == "replay_buffer" and keep_replay_buffers)
            or (kind == "vecnormalize" and keep_vecnormalize)
        )
        if not should_keep_kind or step not in keep_steps:
            path.unlink()
            deleted.append(path)

    return deleted
