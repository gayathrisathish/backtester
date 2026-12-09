"""Freezing the rules before the out-of-sample run, and allowing that run only once.

The plan says: develop on 2010-2018, freeze the rules, then run 2019-Nov 2026 ONCE. A promise
is easy to break by accident (re-run "just to check", tweak a setting, re-run), so the code
enforces it:

1. ``scripts/freeze_rules.py`` writes a freeze record (``evaluation.freeze_file``):
   - the rules: every config value that changes the out-of-sample result (capital, momentum,
     execution and costs, the OOS dates, Sharpe settings), and a SHA-256 fingerprint of them;
   - a fingerprint of the engine code (every .py under src/backtester/ plus the OOS script);
   - the SHA-256 of each cleaned data file, and the git commit.
   You commit that file, so git history shows WHEN the rules were frozen, before any result.
2. ``scripts/run_out_of_sample.py`` refuses to run unless the current rules, code and data all
   match the freeze record exactly. Changing one setting after freezing means re-freezing,
   which keeps the old record in ``superseded`` (nothing is silently overwritten).
3. Every out-of-sample attempt is appended to a log (``evaluation.oos_log``) BEFORE it starts.
   If the log already has an attempt, the script refuses, unless ``--force-rerun`` with a
   written ``--reason``, which is logged too. So a re-run is possible (e.g. after a crash)
   but never invisible.

What this cannot do: stop someone deleting the files. It is a guard against accidents and a
paper trail for honesty, not security. Committing both files to git is what makes the trail
trustworthy.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from backtester.config import REPO_ROOT
from backtester.experiment import data_files
from backtester.reporting import file_sha256, git_state

# Config values that decide the out-of-sample result. Paths (where files live) are left out:
# moving the repo must not unfreeze it.
RULE_KEYS = (
    "initial_capital",
    "in_sample_end",
    "momentum",
    "execution",
    "out_of_sample",
)
REPORTING_RULE_KEYS = ("risk_free_rate", "periods_per_year")

# Code that produces the out-of-sample numbers.
CODE_GLOBS = ("src/backtester/**/*.py", "scripts/run_out_of_sample.py")


class FreezeError(RuntimeError):
    """The out-of-sample run is not allowed (not frozen, changed since, or already run)."""


def frozen_rules(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The part of config/backtest.yaml that the freeze covers, as plain JSON-able values."""
    missing = [k for k in RULE_KEYS if k not in cfg]
    if missing:
        raise FreezeError(f"config is missing {missing}")
    rules = {k: cfg[k] for k in RULE_KEYS}
    rules["reporting"] = {k: cfg["reporting"][k] for k in REPORTING_RULE_KEYS}
    # Round-trip through JSON so dates and numbers compare the same way every time.
    return json.loads(json.dumps(rules, default=str, sort_keys=True))


def fingerprint(obj: Any) -> str:
    """SHA-256 of a canonical JSON encoding (sorted keys, no spaces)."""
    text = json.dumps(obj, default=str, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def code_fingerprint(root: Path = REPO_ROOT) -> str:
    """SHA-256 over the engine code: each file's path and bytes, in sorted order."""
    h = hashlib.sha256()
    files = sorted({p for g in CODE_GLOBS for p in root.glob(g) if p.is_file()})
    for p in files:
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def data_fingerprints(data_cfg: Mapping[str, Any]) -> dict[str, str]:
    """SHA-256 of each input data file named in the data config."""
    return {k: file_sha256(p) for k, p in data_files(data_cfg).items()}


def make_freeze_record(
    cfg: Mapping[str, Any], data_cfg: Mapping[str, Any], note: str = ""
) -> dict[str, Any]:
    """Everything the out-of-sample run will be checked against."""
    rules = frozen_rules(cfg)
    return {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "rules": rules,
        "rules_sha256": fingerprint(rules),
        "code_sha256": code_fingerprint(),
        "data_sha256": data_fingerprints(data_cfg),
        "git": git_state(),
    }


def load_json(path: Path) -> Any:
    """Read a JSON file."""
    with path.open() as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    """Write JSON atomically (temp file then rename), so a crash never leaves a half-written log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, default=str, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)  # never leaves a half-written record


def write_freeze(path: Path, record: dict[str, Any], refreeze_reason: str | None = None) -> None:
    """Save a freeze record. An existing one is only replaced with a reason, and is kept.

    Re-freezing after the out-of-sample run has happened is refused outright: the rules can
    no longer be "frozen before looking".
    """
    if path.exists():
        if not refreeze_reason:
            raise FreezeError(
                f"{path} already exists: the rules are already frozen. To freeze again, pass "
                "--refreeze --reason '...'; the old record is kept in 'superseded'."
            )
        old = load_json(path)
        record = {
            **record,
            "refreeze_reason": refreeze_reason,
            "superseded": [*old.pop("superseded", []), old],
        }
    write_json(path, record)


def verify_freeze(
    record: Mapping[str, Any], cfg: Mapping[str, Any], data_cfg: Mapping[str, Any]
) -> list[str]:
    """Every way the current rules, code or data differ from the freeze record (empty = OK)."""
    problems: list[str] = []
    rules = frozen_rules(cfg)
    if fingerprint(rules) != record.get("rules_sha256"):
        old = record.get("rules", {})
        changed = sorted(
            k for k in set(rules) | set(old) if fingerprint(rules.get(k)) != fingerprint(old.get(k))
        )
        problems.append(f"rules changed since the freeze (sections: {', '.join(changed)})")
    if code_fingerprint() != record.get("code_sha256"):
        problems.append(
            "engine code (src/backtester/ or scripts/run_out_of_sample.py) changed since the freeze"
        )
    now = data_fingerprints(data_cfg)
    for k, h in now.items():
        if record.get("data_sha256", {}).get(k) != h:
            problems.append(f"data file '{k}' changed since the freeze")
    return problems


# ----- the out-of-sample attempt log -----------------------------------------------------------


def read_log(path: Path) -> list[dict[str, Any]]:
    """Read the out-of-sample attempt log; an empty list if it does not exist yet."""
    return load_json(path) if path.exists() else []


def check_not_run(log: list[dict[str, Any]], force_reason: str | None) -> None:
    """Refuse if any attempt is logged, unless forced with a written reason."""
    if not log:
        return
    if force_reason:
        return
    last = log[-1]
    raise FreezeError(
        f"The out-of-sample run has already been attempted {len(log)} time(s); the last one "
        f"started {last.get('started_at')} with status '{last.get('status')}'. It is meant to "
        "run once. If you really must run it again (e.g. the last attempt crashed before "
        "saving), pass --force-rerun --reason '...'; the reason is logged."
    )


def log_attempt(path: Path, entry: dict[str, Any]) -> int:
    """Append an attempt and return its position in the log."""
    log = read_log(path)
    log.append(entry)
    write_json(path, log)
    return len(log) - 1


def update_attempt(path: Path, position: int, **fields: Any) -> None:
    """Update fields of one entry in the attempt log, in place."""
    log = read_log(path)
    log[position].update(fields)
    write_json(path, log)
