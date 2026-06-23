from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from arcade_rl.baselines import run_and_save_random_baseline
from arcade_rl.config import load_config
from arcade_rl.envs import check_env
from arcade_rl.evaluate import evaluate_and_save
from arcade_rl.plots import generate_plots
from arcade_rl.schema import validate_config
from arcade_rl.stats import aggregate_results
from arcade_rl.train import train_agent
from arcade_rl.video import create_side_by_side_video
from arcade_rl.video import create_grid_video
from arcade_rl.video import record_agent


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ArcadeRL experiment pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    env_check = subparsers.add_parser("env-check", help="Create and step through the Atari environment")
    env_check.add_argument("--env-id", default="ALE/SpaceInvaders-v5")
    env_check.add_argument("--steps", type=int, default=20)

    baseline = subparsers.add_parser("baseline", help="Run the random policy baseline")
    baseline.add_argument("--config", default="configs/random.yaml")
    _add_common_run_overrides(baseline)
    baseline.add_argument("--episodes", type=int, help="Override evaluation episode count")
    baseline.add_argument("--output-path", help="Override output CSV path")
    baseline.add_argument("--summary-path", help="Override summary JSON path")

    train = subparsers.add_parser("train", help="Train a configured RL agent")
    train.add_argument("--config", required=True)
    train.add_argument("--timesteps", type=int, help="Override total training timesteps")
    train.add_argument("--resume-from", help="Continue training from a saved model checkpoint")
    _add_common_run_overrides(train)
    train.add_argument("--model-dir", help="Override model output directory")
    train.add_argument("--tensorboard-log", help="Override TensorBoard log directory")

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a saved RL agent")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--episodes", type=int, help="Override evaluation episode count")
    _add_common_run_overrides(evaluate)
    evaluate.add_argument("--output-path", help="Override output CSV path")
    evaluate.add_argument("--summary-path", help="Override summary JSON path")

    plot = subparsers.add_parser("plot", help="Generate plots from results CSV files")
    plot.add_argument("--results-dir", default="results")

    aggregate = subparsers.add_parser("aggregate", help="Aggregate seeded result CSV files")
    aggregate.add_argument("--results-dir", default="results")
    aggregate.add_argument("--output", default="results/aggregate_summary.csv")

    validate = subparsers.add_parser("validate-config", help="Validate an experiment config")
    validate.add_argument("--config", required=True)
    validate.add_argument(
        "--for-command",
        choices=["baseline", "train", "evaluate"],
        default="train",
        dest="validation_command",
    )

    record = subparsers.add_parser("record", help="Record a gameplay video for a saved agent")
    record.add_argument("--config", required=True)
    record.add_argument("--model", required=True)
    _add_common_run_overrides(record)
    record.add_argument("--video-dir", default="videos")
    record.add_argument("--max-steps", type=int, default=5000)
    record.add_argument(
        "--render-scale",
        type=int,
        default=4,
        help="Nearest-neighbor scale factor for recorded video frames.",
    )
    record.add_argument(
        "--fps",
        type=int,
        help="Output video frames per second. Lower values make bullets easier to inspect.",
    )
    record.add_argument(
        "--wrapper-frame-skip",
        type=int,
        help="Override AtariWrapper frame skip for recording inspection videos.",
    )
    record.add_argument(
        "--terminal-on-life-loss",
        action="store_true",
        help="End the recorded episode on first life loss, matching Atari training episodes.",
    )

    compare_video = subparsers.add_parser("compare-video", help="Create a side-by-side comparison video")
    compare_video.add_argument("--left", required=True)
    compare_video.add_argument("--right", required=True)
    compare_video.add_argument("--output", required=True)
    compare_video.add_argument("--left-label", default="Before")
    compare_video.add_argument("--right-label", default="After")

    grid_video = subparsers.add_parser("grid-video", help="Create a labeled grid comparison video")
    grid_video.add_argument("--inputs", nargs="+", required=True)
    grid_video.add_argument("--output", required=True)
    grid_video.add_argument("--labels", nargs="+")
    grid_video.add_argument("--columns", type=int, default=3)

    return parser


def _add_common_run_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, help="Override training/random seed")
    parser.add_argument("--eval-seed", type=int, help="Override evaluation seed")
    parser.add_argument("--run-name", help="Override run name used in logs and summaries")


def _apply_common_run_overrides(config: dict[str, object], args: argparse.Namespace) -> None:
    for arg_name, config_name in (
        ("seed", "seed"),
        ("eval_seed", "eval_seed"),
        ("run_name", "run_name"),
        ("episodes", "episodes"),
        ("output_path", "output_path"),
        ("summary_path", "summary_path"),
        ("model_dir", "model_dir"),
        ("tensorboard_log", "tensorboard_log"),
    ):
        if hasattr(args, arg_name):
            value = getattr(args, arg_name)
            if value is not None:
                config[config_name] = value


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "env-check":
            _print_json(check_env(env_id=args.env_id, steps=args.steps))
            return

        if args.command == "baseline":
            config = load_config(args.config)
            _apply_common_run_overrides(config, args)
            validate_config(config, "baseline")
            _print_json(run_and_save_random_baseline(config))
            return

        if args.command == "train":
            config = load_config(args.config)
            _apply_common_run_overrides(config, args)
            if args.timesteps is not None:
                config["total_timesteps"] = args.timesteps
            if args.resume_from is not None:
                config["resume_from"] = args.resume_from
            validate_config(config, "train")
            _print_json(train_agent(config))
            return

        if args.command == "evaluate":
            config = load_config(args.config)
            _apply_common_run_overrides(config, args)
            validate_config(config, "evaluate")
            _print_json(evaluate_and_save(config, args.model))
            return

        if args.command == "plot":
            paths = generate_plots(args.results_dir)
            _print_json({"plots": [str(Path(path)) for path in paths]})
            return

        if args.command == "aggregate":
            summary_path = aggregate_results(args.results_dir, args.output)
            _print_json({"summary": str(summary_path)})
            return

        if args.command == "validate-config":
            config = load_config(args.config)
            validate_config(config, args.validation_command)
            _print_json({"config": args.config, "valid_for": args.validation_command})
            return

        if args.command == "record":
            config = load_config(args.config)
            _apply_common_run_overrides(config, args)
            output_dir = record_agent(
                config,
                args.model,
                args.video_dir,
                max_steps=args.max_steps,
                terminal_on_life_loss=args.terminal_on_life_loss,
                render_scale=args.render_scale,
                fps=args.fps,
                wrapper_frame_skip=args.wrapper_frame_skip,
            )
            _print_json({"video_dir": str(output_dir)})
            return

        if args.command == "grid-video":
            output_path = create_grid_video(
                args.inputs,
                args.output,
                labels=args.labels,
                columns=args.columns,
            )
            _print_json({"video": str(output_path)})
            return

        if args.command == "compare-video":
            output_path = create_side_by_side_video(
                args.left,
                args.right,
                args.output,
                left_label=args.left_label,
                right_label=args.right_label,
            )
            _print_json({"video": str(output_path)})
            return
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
