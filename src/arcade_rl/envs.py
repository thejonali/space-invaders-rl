from __future__ import annotations

from typing import Any


def register_atari_envs() -> None:
    try:
        import ale_py
        import gymnasium as gym
    except ImportError as exc:
        raise RuntimeError(
            "Atari dependencies are not installed. Run `pip install -e \".[dev]\"` "
            "or install `gymnasium[atari,accept-rom-license] ale-py`."
        ) from exc

    gym.register_envs(ale_py)


def make_raw_env(env_id: str, seed: int | None = None, render_mode: str | None = None):
    register_atari_envs()

    import gymnasium as gym

    env = gym.make(env_id, render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def make_training_env(config: dict[str, Any]):
    register_atari_envs()

    from stable_baselines3.common.env_util import make_atari_env
    from stable_baselines3.common.vec_env import VecFrameStack

    env = make_atari_env(
        config["env_id"],
        n_envs=int(config.get("n_envs", 1)),
        seed=int(config.get("seed", 42)),
        env_kwargs=_ale_env_kwargs(config),
        wrapper_kwargs=_atari_wrapper_kwargs(config),
    )
    return VecFrameStack(env, n_stack=int(config.get("frame_stack", 4)))


def make_evaluation_env(config: dict[str, Any]):
    register_atari_envs()

    from stable_baselines3.common.env_util import make_atari_env
    from stable_baselines3.common.vec_env import VecFrameStack

    env = make_atari_env(
        config["env_id"],
        n_envs=1,
        seed=int(config.get("eval_seed", config.get("seed", 42))),
        env_kwargs=_ale_env_kwargs(config),
        wrapper_kwargs=_atari_wrapper_kwargs(
            config,
            terminal_on_life_loss=bool(config.get("eval_terminal_on_life_loss", False)),
            clip_reward=bool(config.get("eval_clip_reward", False)),
        ),
    )
    return VecFrameStack(env, n_stack=int(config.get("frame_stack", 4)))


def check_env(env_id: str = "ALE/SpaceInvaders-v5", steps: int = 20) -> dict[str, Any]:
    env = make_raw_env(env_id)
    obs, _info = env.reset()

    total_reward = 0.0
    for _ in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _info = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            obs, _info = env.reset()

    result = {
        "env_id": env_id,
        "steps": steps,
        "total_reward": total_reward,
        "observation_shape": getattr(obs, "shape", None),
        "action_space": str(env.action_space),
    }
    env.close()
    return result


def _ale_env_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "frameskip": int(config.get("env_frameskip", 1)),
        "repeat_action_probability": float(config.get("repeat_action_probability", 0.0)),
    }


def _atari_wrapper_kwargs(
    config: dict[str, Any],
    terminal_on_life_loss: bool | None = None,
    clip_reward: bool | None = None,
) -> dict[str, Any]:
    if terminal_on_life_loss is None:
        terminal_on_life_loss = bool(config.get("terminal_on_life_loss", True))
    if clip_reward is None:
        clip_reward = bool(config.get("clip_reward", True))

    return {
        "frame_skip": int(config.get("wrapper_frame_skip", 4)),
        "terminal_on_life_loss": terminal_on_life_loss,
        "clip_reward": clip_reward,
    }
