from arcade_rl.cli import build_parser
from arcade_rl.cli import main


def test_cli_accepts_env_check_command():
    args = build_parser().parse_args(["env-check", "--steps", "1"])

    assert args.command == "env-check"
    assert args.steps == 1


def test_cli_accepts_train_command():
    args = build_parser().parse_args(
        [
            "train",
            "--config",
            "configs/ppo.yaml",
            "--timesteps",
            "10",
            "--resume-from",
            "models/ppo/checkpoints/ppo_space_invaders_50000_steps.zip",
            "--seed",
            "7",
            "--eval-seed",
            "1007",
            "--run-name",
            "ppo_seed_7",
            "--model-dir",
            "models/ppo/seed_7",
            "--tensorboard-log",
            "tensorboard/ppo/seed_7",
        ]
    )

    assert args.command == "train"
    assert args.config == "configs/ppo.yaml"
    assert args.timesteps == 10
    assert args.resume_from == "models/ppo/checkpoints/ppo_space_invaders_50000_steps.zip"
    assert args.seed == 7
    assert args.eval_seed == 1007
    assert args.run_name == "ppo_seed_7"
    assert args.model_dir == "models/ppo/seed_7"
    assert args.tensorboard_log == "tensorboard/ppo/seed_7"


def test_cli_accepts_evaluate_output_overrides():
    args = build_parser().parse_args(
        [
            "evaluate",
            "--config",
            "configs/dqn.yaml",
            "--model",
            "models/dqn/seed_1/final.zip",
            "--seed",
            "1",
            "--eval-seed",
            "1001",
            "--run-name",
            "dqn_seed_1",
            "--episodes",
            "50",
            "--output-path",
            "results/dqn/seed_1_scores.csv",
            "--summary-path",
            "results/dqn/seed_1_summary.json",
        ]
    )

    assert args.command == "evaluate"
    assert args.seed == 1
    assert args.eval_seed == 1001
    assert args.run_name == "dqn_seed_1"
    assert args.episodes == 50
    assert args.output_path == "results/dqn/seed_1_scores.csv"
    assert args.summary_path == "results/dqn/seed_1_summary.json"


def test_cli_accepts_aggregate_command():
    args = build_parser().parse_args(
        [
            "aggregate",
            "--results-dir",
            "results",
            "--output",
            "results/aggregate_summary.csv",
        ]
    )

    assert args.command == "aggregate"
    assert args.results_dir == "results"
    assert args.output == "results/aggregate_summary.csv"


def test_cli_accepts_validate_config_command():
    args = build_parser().parse_args(
        [
            "validate-config",
            "--config",
            "configs/dqn.yaml",
            "--for-command",
            "train",
        ]
    )

    assert args.command == "validate-config"
    assert args.config == "configs/dqn.yaml"
    assert args.validation_command == "train"


def test_cli_accepts_record_options():
    args = build_parser().parse_args(
        [
            "record",
            "--config",
            "configs/ppo_pilot.yaml",
            "--model",
            "models/ppo_pilot/final.zip",
            "--seed",
            "1",
            "--eval-seed",
            "1001",
            "--run-name",
            "ppo_seed_1",
            "--video-dir",
            "videos",
            "--max-steps",
            "1000",
            "--render-scale",
            "5",
            "--fps",
            "10",
            "--wrapper-frame-skip",
            "1",
        ]
    )

    assert args.command == "record"
    assert args.seed == 1
    assert args.eval_seed == 1001
    assert args.run_name == "ppo_seed_1"
    assert args.max_steps == 1000
    assert args.render_scale == 5
    assert args.fps == 10
    assert args.wrapper_frame_skip == 1
    assert args.terminal_on_life_loss is False


def test_cli_accepts_grid_video_command():
    args = build_parser().parse_args(
        [
            "grid-video",
            "--inputs",
            "videos/a.mp4",
            "videos/b.mp4",
            "--output",
            "videos/grid.mp4",
            "--labels",
            "A",
            "B",
            "--columns",
            "2",
        ]
    )

    assert args.command == "grid-video"
    assert args.inputs == ["videos/a.mp4", "videos/b.mp4"]
    assert args.output == "videos/grid.mp4"
    assert args.labels == ["A", "B"]
    assert args.columns == 2


def test_cli_accepts_compare_video_command():
    args = build_parser().parse_args(
        [
            "compare-video",
            "--left",
            "videos/a.mp4",
            "--right",
            "videos/b.mp4",
            "--output",
            "videos/compare.mp4",
            "--left-label",
            "Pilot",
            "--right-label",
            "Final",
        ]
    )

    assert args.command == "compare-video"
    assert args.left_label == "Pilot"
    assert args.right_label == "Final"


def test_cli_reports_runtime_errors_without_traceback(monkeypatch, capsys):
    def fail_env_check(*_args, **_kwargs):
        raise RuntimeError("dependency missing")

    monkeypatch.setattr("arcade_rl.cli.check_env", fail_env_check)

    try:
        main(["env-check"])
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("Expected SystemExit")

    captured = capsys.readouterr()
    assert "error: dependency missing" in captured.err
