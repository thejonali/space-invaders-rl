import json

from arcade_rl.manifest import write_run_manifest


def test_write_run_manifest_creates_json_file(tmp_path):
    manifest_path = write_run_manifest(
        {
            "algorithm": "dqn",
            "env_id": "ALE/SpaceInvaders-v5",
            "seed": 3,
            "run_name": "dqn_seed_3",
            "manifest_dir": tmp_path,
        },
        "train",
        {"model_path": "models/dqn/seed_3/final.zip"},
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["event"] == "train"
    assert manifest["config"]["seed"] == 3
    assert manifest["payload"]["model_path"] == "models/dqn/seed_3/final.zip"
    assert "runtime" in manifest
