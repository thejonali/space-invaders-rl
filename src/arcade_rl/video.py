from __future__ import annotations

from pathlib import Path
from typing import Any

from arcade_rl.envs import register_atari_envs


def record_agent(
    config: dict[str, Any],
    model_path: str | Path,
    video_dir: str | Path = "videos",
    max_steps: int = 5000,
    terminal_on_life_loss: bool = False,
    render_scale: int = 4,
    fps: int | None = None,
    wrapper_frame_skip: int | None = None,
) -> Path:
    register_atari_envs()

    import gymnasium as gym
    import imageio.v2 as imageio
    from stable_baselines3.common.atari_wrappers import (
        ClipRewardEnv,
        EpisodicLifeEnv,
        FireResetEnv,
        NoopResetEnv,
        WarpFrame,
    )
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

    algorithm = str(config["algorithm"]).lower()
    if algorithm == "ppo":
        from stable_baselines3 import PPO as ModelClass
    elif algorithm == "dqn":
        from stable_baselines3 import DQN as ModelClass
    else:
        raise ValueError(f"Unsupported video algorithm: {algorithm}")

    output_dir = Path(video_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_stem = Path(model_path).stem
    effective_frame_skip = int(wrapper_frame_skip or config.get("wrapper_frame_skip", 4))
    output_fps = int(fps or 60)
    name_prefix = _video_name_prefix(
        config,
        model_stem,
        render_scale,
        effective_frame_skip,
        output_fps,
    )
    output_path = output_dir / f"{name_prefix}.mp4"
    writer = imageio.get_writer(str(output_path), fps=output_fps, macro_block_size=1)

    def make_env():
        env = gym.make(
            config["env_id"],
            render_mode="rgb_array",
            frameskip=int(config.get("env_frameskip", 1)),
            repeat_action_probability=float(config.get("repeat_action_probability", 0.0)),
        )
        seed = config.get("eval_seed", config.get("seed"))
        if seed is not None:
            env.reset(seed=int(seed))
            env.action_space.seed(int(seed))
        env = NoopResetEnv(env, noop_max=int(config.get("noop_max", 30)))
        env = _make_capturing_max_and_skip_env(
            gym,
            env,
            writer=writer,
            skip=effective_frame_skip,
            render_scale=render_scale,
        )
        if terminal_on_life_loss:
            env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = WarpFrame(env)
        env = ClipRewardEnv(env)
        return env

    env = DummyVecEnv([make_env])
    env = VecFrameStack(env, n_stack=int(config.get("frame_stack", 4)))
    env = VecTransposeImage(env)

    try:
        model = ModelClass.load(str(model_path), env=env)
        obs = env.reset()
        done = False
        steps = 0

        while not done and steps < max_steps:
            action, _state = model.predict(obs, deterministic=True)
            obs, _reward, done, _info = env.step(action)
            done = bool(done[0])
            steps += 1
    finally:
        env.close()
        writer.close()

    return output_dir


def create_grid_video(
    input_paths: list[str | Path],
    output_path: str | Path,
    labels: list[str] | None = None,
    columns: int = 3,
) -> Path:
    import cv2
    import imageio.v2 as imageio
    import numpy as np

    if not input_paths:
        raise ValueError("At least one input video is required")

    paths = [Path(path) for path in input_paths]
    labels = labels or [path.stem for path in paths]
    if len(labels) != len(paths):
        raise ValueError("Number of labels must match number of input videos")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    readers = [imageio.get_reader(str(path)) for path in paths]
    try:
        metadata = [reader.get_meta_data() for reader in readers]
        fps = int(round(min(item.get("fps", 60) for item in metadata)))
        frame_counts = [_video_frame_count(item) for item in metadata]
        frame_count = max(frame_counts)

        first_frames = [reader.get_data(0) for reader in readers]
        height = min(frame.shape[0] for frame in first_frames)
        width = min(frame.shape[1] for frame in first_frames)
        columns = max(1, int(columns))
        rows = (len(paths) + columns - 1) // columns

        writer = imageio.get_writer(str(output_path), fps=fps, macro_block_size=1)
        last_frames = [_resize_frame(frame, width, height) for frame in first_frames]
        try:
            for index in range(frame_count):
                cells = []
                for reader_index, reader in enumerate(readers):
                    if index < frame_counts[reader_index]:
                        last_frames[reader_index] = _resize_frame(
                            reader.get_data(index),
                            width,
                            height,
                        )
                    frame = last_frames[reader_index].copy()
                    _draw_label(frame, labels[reader_index], x=18, y=40)
                    cells.append(frame)

                while len(cells) < rows * columns:
                    cells.append(np.zeros((height, width, 3), dtype=cells[0].dtype))

                row_frames = []
                for row in range(rows):
                    start = row * columns
                    row_frames.append(np.concatenate(cells[start : start + columns], axis=1))
                writer.append_data(np.concatenate(row_frames, axis=0))
        finally:
            writer.close()
    finally:
        for reader in readers:
            reader.close()

    return output_path


def create_side_by_side_video(
    left_path: str | Path,
    right_path: str | Path,
    output_path: str | Path,
    left_label: str = "Before",
    right_label: str = "After",
) -> Path:
    import cv2
    import imageio.v2 as imageio
    import numpy as np

    left_path = Path(left_path)
    right_path = Path(right_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    left_reader = imageio.get_reader(str(left_path))
    right_reader = imageio.get_reader(str(right_path))
    left_meta = left_reader.get_meta_data()
    right_meta = right_reader.get_meta_data()
    fps = int(round(min(left_meta.get("fps", 60), right_meta.get("fps", 60))))

    left_count = _video_frame_count(left_meta)
    right_count = _video_frame_count(right_meta)
    frame_count = min(left_count, right_count)

    first_left = left_reader.get_data(0)
    first_right = right_reader.get_data(0)
    height = min(first_left.shape[0], first_right.shape[0])
    width = min(first_left.shape[1], first_right.shape[1])

    writer = imageio.get_writer(str(output_path), fps=fps, macro_block_size=1)
    try:
        for index in range(frame_count):
            left_frame = _resize_frame(left_reader.get_data(index), width, height)
            right_frame = _resize_frame(right_reader.get_data(index), width, height)
            combined = np.concatenate([left_frame, right_frame], axis=1)
            _draw_label(combined, left_label, x=24, y=48)
            _draw_label(combined, right_label, x=width + 24, y=48)
            writer.append_data(combined)
    finally:
        left_reader.close()
        right_reader.close()
        writer.close()

    return output_path


def _video_frame_count(metadata: dict[str, Any]) -> int:
    frame_count = metadata.get("nframes")
    if isinstance(frame_count, int) and frame_count > 0:
        return frame_count
    return int(float(metadata["duration"]) * float(metadata["fps"]))


def _resize_frame(frame, width: int, height: int):
    import cv2

    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_NEAREST)


def _draw_label(frame, label: str, x: int, y: int) -> None:
    import cv2

    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)


def _make_capturing_max_and_skip_env(gym, env, writer, skip: int = 4, render_scale: int = 4):
    class CapturingMaxAndSkipEnv(gym.Wrapper):
        def __init__(self, wrapped_env, video_writer, frame_skip: int, scale: int):
            super().__init__(wrapped_env)
            self.writer = video_writer
            self.skip = max(1, int(frame_skip))
            self.render_scale = max(1, int(scale))

            import numpy as np

            assert wrapped_env.observation_space.shape is not None
            assert wrapped_env.observation_space.dtype is not None
            self._obs_buffer = np.zeros(
                (2, *wrapped_env.observation_space.shape),
                dtype=wrapped_env.observation_space.dtype,
            )

        def step(self, action: int):
            total_reward = 0.0
            terminated = truncated = False
            info = {}

            for index in range(self.skip):
                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += float(reward)
                self._append_render_frame()
                if index == self.skip - 2:
                    self._obs_buffer[0] = obs
                if index == self.skip - 1:
                    self._obs_buffer[1] = obs
                if terminated or truncated:
                    break

            max_frame = self._obs_buffer.max(axis=0)
            return max_frame, total_reward, terminated, truncated, info

        def _append_render_frame(self):
            frame = self.env.render()
            if self.render_scale > 1:
                frame = frame.repeat(self.render_scale, axis=0).repeat(self.render_scale, axis=1)
            self.writer.append_data(frame)

    return CapturingMaxAndSkipEnv(env, writer, skip, render_scale)


def _video_name_prefix(
    config: dict[str, Any],
    model_stem: str,
    render_scale: int,
    wrapper_frame_skip: int,
    fps: int | None,
) -> str:
    fps_label = f"{fps}fps" if fps else "defaultfps"
    raw_name = (
        f"{config.get('run_name', config['algorithm'])}_{model_stem}_"
        f"{render_scale}x_skip{wrapper_frame_skip}_{fps_label}"
    )
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in raw_name)
