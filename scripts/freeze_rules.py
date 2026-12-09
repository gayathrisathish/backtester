"""Freeze the strategy rules before the one-time out-of-sample run.

Usage (from the repo root), once the in-sample work is finished:
    uv run python scripts/freeze_rules.py --note "in-sample review done"

It prints the rules it is about to freeze and asks you to type FREEZE. It then writes
`evaluation.freeze_file` (evaluation/frozen_rules.json): the rules, a fingerprint of them, of the
engine code and of the data files, and the git commit. COMMIT THAT FILE straight away: the
commit time is the public proof that the rules were fixed before any 2019+ result existed.

scripts/run_out_of_sample.py will only run if the config, code and data still match it.
Freezing again needs --refreeze --reason '...' (the old record is kept), and is refused once
the out-of-sample run has happened. See backtester/freeze.py and docs/EVALUATION.md.
"""

import argparse
import json
import sys

from backtester.config import load_config, repo_path
from backtester.experiment import fail
from backtester.freeze import FreezeError, make_freeze_record, read_log, write_freeze
from backtester.runstore import list_runs


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument("--note", default="", help="why you are freezing now (saved)")
    parser.add_argument("--refreeze", action="store_true", help="replace an existing freeze")
    parser.add_argument("--reason", default="", help="required with --refreeze (saved)")
    parser.add_argument("--yes", action="store_true", help="skip the typed confirmation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    ev = cfg["evaluation"]
    freeze_path = repo_path(ev["freeze_file"])
    if read_log(repo_path(ev["oos_log"])):
        return fail(
            "The out-of-sample run has already been attempted, so the rules can no longer be "
            "frozen 'before looking'. The existing freeze record stays as it is."
        )
    if args.refreeze and not args.reason.strip():
        return fail("--refreeze needs --reason '...' (it is saved in the record).")
    if freeze_path.exists() and not args.refreeze:
        return fail(
            f"{freeze_path} already exists: the rules are already frozen. To freeze again, "
            "pass --refreeze --reason '...'; the old record is kept in 'superseded'."
        )

    try:
        record = make_freeze_record(cfg, data_cfg, note=args.note)
    except (FreezeError, FileNotFoundError) as exc:
        return fail(str(exc))

    print("Rules to freeze:")
    print(json.dumps(record["rules"], indent=2, default=str))
    print(f"\nrules  sha256 {record['rules_sha256'][:16]}...")
    print(f"code   sha256 {record['code_sha256'][:16]}...")
    print(f"git commit    {(record['git']['commit'] or 'unknown')[:7]}")

    # Warnings, not refusals: they are recorded in the file either way.
    if record["git"]["uncommitted_changes"]:
        print(
            "\nWARNING: the code has uncommitted changes. Commit first so the freeze points at "
            "a commit that really contains the frozen code."
        )
    runs, _ = list_runs(repo_path(cfg["reporting"]["runs_dir"]))
    if not any(not r.out_of_sample and r.name.startswith("momentum-") for r in runs):
        print("\nWARNING: no saved in-sample run of the main rules found in runs/.")

    if not args.yes:
        answer = input("\nType FREEZE to freeze these rules (anything else cancels): ")
        if answer.strip() != "FREEZE":
            print("Cancelled; nothing written.")
            return 1
    try:
        write_freeze(freeze_path, record, refreeze_reason=args.reason if args.refreeze else None)
    except FreezeError as exc:
        return fail(str(exc))
    print(f"\nFrozen: {freeze_path}")
    print("Next: commit it now (see docs/EVALUATION.md), then run scripts/run_out_of_sample.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
