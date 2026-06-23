from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from datetime import timezone
from importlib import metadata
from pathlib import Path
from typing import Any


PACKAGES = ["stable_baselines3", "gymnasium", "ale_py", "torch", "numpy"]


def write_run_manifest(
    config: dict[str, Any],
    event: str,
    payload: dict[str, Any],
    manifest_dir: str | Path = "runs",
) -> Path:
    output_dir = Path(config.get("manifest_dir", manifest_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = str(config.get("run_name", config.get("algorithm", "run")))
    seed = str(config.get("seed", "unknown"))
    run_id = _safe_name(f"{timestamp}_{event}_{run_name}_seed_{seed}")
    output_path = output_dir / f"{run_id}.json"

    manifest = {
        "run_id": run_id,
        "event": event,
        "timestamp_utc": timestamp,
        "runtime": _runtime_metadata(),
        "git": _git_metadata(),
        "config": config,
        "payload": payload,
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True, default=str)
        file.write("\n")

    return output_path


def _runtime_metadata() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {package: _package_version(package) for package in PACKAGES},
    }


def _package_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _git_metadata() -> dict[str, Any]:
    return {
        "commit": _git_output(["git", "rev-parse", "HEAD"]),
        "dirty": bool(_git_output(["git", "status", "--porcelain"])),
    }


def _git_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)
