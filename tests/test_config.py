from pathlib import Path

from arcade_rl.config import load_config


def test_load_config_reads_yaml_mapping(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("algorithm: random\nepisodes: 3\n", encoding="utf-8")

    config = load_config(config_path)

    assert config["algorithm"] == "random"
    assert config["episodes"] == 3
    assert config["config_path"] == str(config_path)


def test_checked_in_configs_load_and_have_required_keys():
    required = {"algorithm", "env_id", "seed"}

    for config_path in Path("configs").rglob("*.yaml"):
        config = load_config(config_path)
        missing = required - set(config)
        assert not missing, f"{config_path} missing {sorted(missing)}"

        if config["algorithm"] in {"ppo", "dqn"}:
            assert "total_timesteps" in config
            assert "model_dir" in config
            assert "policy" in config
