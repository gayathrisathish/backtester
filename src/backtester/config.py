"""Loading YAML configuration files.

Every tunable value (dates, paths, thresholds, costs, lookbacks) lives in config/*.yaml so that
nothing is hardcoded and each run can save the exact settings it used.
"""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file and return it as a nested dict.

    Relative paths are resolved against the repository root, so scripts work from any directory.
    """
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open() as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    return config


def repo_path(relative: str | Path) -> Path:
    """Turn a path from a config file (relative to the repo root) into an absolute path."""
    p = Path(relative)
    return p if p.is_absolute() else REPO_ROOT / p
