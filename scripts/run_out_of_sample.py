"""The ONE out-of-sample run: the frozen main rules on 2019 to Nov 2026.

Usage (from the repo root), only after scripts/freeze_rules.py and committing its file:
    uv run python scripts/run_out_of_sample.py

Before reading any 2019+ price it checks, and refuses if any check fails:
1. a freeze record exists (`evaluation.freeze_file`);
2. the rules in config/backtest.yaml, the engine code and the data files are exactly the ones
   frozen (fingerprints match);
3. the attempt log (`evaluation.oos_log`) is empty: it has never been run. A second run needs
   --force-rerun --reason '...', and the reason is logged next to the first attempt.

Then it asks you to type RUN, logs the attempt as "started", runs the main rules (momentum,
equal-weight universe, Nifty 100; with costs) over `out_of_sample` and saves a normal run
folder (runs/<timestamp>_oos-momentum-12-1-top10/) with the freeze fingerprints in its
manifest. The log entry is then marked "completed" (or "failed"). Commit the log and the run.
Only the main rules are run out-of-sample (decided 2026-12-09); the grid and cost checks are
in-sample tools.
"""

import argparse
import sys
from datetime import date, datetime

from backtester.config import load_config, repo_path
from backtester.experiment import (
    Period,
    fail,
    load_market_data,
    momentum_name,
    run_momentum_experiment,
    summary_table,
)
from backtester.freeze import (
    FreezeError,
    check_not_run,
    load_json,
    log_attempt,
    read_log,
    update_attempt,
    verify_freeze,
)
from backtester.reporting import git_state


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument("--force-rerun", action="store_true", help="run again (logged)")
    parser.add_argument("--reason", default="", help="required with --force-rerun (logged)")
    parser.add_argument("--yes", action="store_true", help="skip the typed confirmation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    ev = cfg["evaluation"]
    freeze_path, log_path = repo_path(ev["freeze_file"]), repo_path(ev["oos_log"])

    # 1. Frozen?
    if not freeze_path.exists():
        return fail(
            f"No freeze record at {freeze_path}. Finish the in-sample work, then run "
            "scripts/freeze_rules.py and commit its file first."
        )
    record = load_json(freeze_path)
    # 2. Nothing changed since?
    try:
        problems = verify_freeze(record, cfg, data_cfg)
    except (FreezeError, FileNotFoundError) as exc:
        return fail(str(exc))
    if problems:
        return fail(
            "Refusing: the rules are not what was frozen.\n  - "
            + "\n  - ".join(problems)
            + "\nUndo the change, or re-freeze deliberately (freeze_rules.py --refreeze)."
        )
    # 3. Never run before?
    if args.force_rerun and not args.reason.strip():
        return fail("--force-rerun needs --reason '...' (it is logged).")
    log = read_log(log_path)
    try:
        check_not_run(log, args.reason if args.force_rerun else None)
    except FreezeError as exc:
        return fail(str(exc))

    period = Period.out_of_sample(cfg)
    in_sample_end = date.fromisoformat(str(cfg["in_sample_end"]))
    if period.start <= in_sample_end:
        return fail(f"out_of_sample.start {period.start} must be after {in_sample_end}.")

    print(
        f"Rules frozen at {record['frozen_at']} (rules {record['rules_sha256'][:12]}...). "
        f"Out-of-sample period {period.start} to {period.end}."
    )
    if not args.yes:
        answer = input("This is the one-time out-of-sample run. Type RUN to go ahead: ")
        if answer.strip() != "RUN":
            print("Cancelled; nothing run, nothing logged.")
            return 1

    # Logged BEFORE any 2019+ price is read: an attempt counts even if it crashes or is stopped.
    position = log_attempt(
        log_path,
        {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "status": "started",
            "rules_sha256": record["rules_sha256"],
            "git": git_state(),
            "forced": bool(log),
            "reason": args.reason if log else "",
        },
    )
    try:
        market = load_market_data(data_cfg, period)
        result = run_momentum_experiment(
            cfg,
            data_cfg,
            market=market,
            period=period,
            name=momentum_name(cfg["momentum"], prefix="oos"),
            command=" ".join(["scripts/run_out_of_sample.py", *sys.argv[1:]]),
            extra_notes=[
                f"Fresh ₹{float(cfg['initial_capital']):,.0f} on {period.start}; "
                f"{period.warmup} to {period.start} is lookback history only.",
                f"Attempt {position + 1} in the out-of-sample log"
                + (f" (forced: {args.reason})" if log else "")
                + ".",
            ],
            manifest_extra={
                "evaluation": {"kind": "out_of_sample", "attempt": position + 1},
                "freeze": {
                    k: record.get(k) for k in ("frozen_at", "rules_sha256", "code_sha256", "git")
                },
            },
            allow_out_of_sample=True,
        )
    except BaseException as exc:  # incl. Ctrl+C: the attempt is still recorded
        update_attempt(log_path, position, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    update_attempt(
        log_path,
        position,
        status="completed",
        finished_at=datetime.now().isoformat(timespec="seconds"),
        run_id=result.run_dir.name,
    )

    eq = result.metrics["strategy"]
    print(f"\n{result.labels['strategy']}, {result.universe_size} stocks, {eq.start} to {eq.end}")
    print(summary_table(result.metrics, result.labels).to_string())
    rf = float(cfg["reporting"]["risk_free_rate"])
    print(f"\nSharpe uses a {rf:.0%} risk-free rate. Cost rates are placeholders.")
    print(f"Saved run: {result.run_dir}")
    print(f"Logged in: {log_path}. Commit both (docs/EVALUATION.md), then run analyze_2020.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
