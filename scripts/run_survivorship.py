"""Phase 9: measure survivorship bias. Same frozen rules, v1 universe vs v2 universe.

Usage (from the repo root, after download_v2_data.py and clean_v2_data.py):
    uv run python scripts/run_survivorship.py --window in-sample      # 2015-2018, any time
    uv run python scripts/run_survivorship.py --window out-of-sample  # 2019-Nov 2026, ONCE

v1 = today's Nifty 100 list (what every earlier run used). v2 = point-in-time membership:
on each signal date only that day's index members can be picked, by the strategy and by the
equal-weight benchmark. Rules, costs, capital and trading days are identical, so
v1 - v2 is the survivorship bias.

in-sample: runs v1 and v2 over `survivorship.in_sample` (2015-2018, 2014 as lookback).
Point-in-time data starts in 2015, so 2010-2014 cannot be compared.

out-of-sample (your decision, 2026-12-09): v1 is NOT re-run. It is the saved one-time run
from scripts/run_out_of_sample.py, found via the out-of-sample log. Only v2 runs, over
the same `out_of_sample` dates. It is a bias measurement, not a second try at the rules:
- the rules (momentum, execution, capital, dates) must match the freeze record exactly.
  Engine code has changed since the freeze (Phase 9 added the universe option, which
  v1 does not use), so only the rules fingerprint is checked;
- the v1 price file must still be the one the one-time run used (SHA-256 in its manifest),
  and the v2 price file must have been built from it;
- it runs once: attempts are logged in `survivorship.oos_log` before any 2019+ price is
  read, and a second attempt needs --force-rerun --reason '...'.

Each window saves the v2 run (and, in-sample, the v1 run) to runs/ as normal run folders,
plus reports/survivorship/<time>_<window>/ with gap.csv, coverage_by_symbol.csv,
coverage_by_date.csv, v1_nonmember_picks.csv, v1_vs_v2.png and summary.md.
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from backtester.config import load_config, repo_path
from backtester.evaluation import save_summary
from backtester.experiment import (
    ExperimentResult,
    MarketData,
    Period,
    check_in_sample,
    data_files,
    fail,
    load_market_data,
    momentum_name,
    run_momentum_experiment,
)
from backtester.freeze import (
    FreezeError,
    check_not_run,
    fingerprint,
    frozen_rules,
    load_json,
    log_attempt,
    read_log,
    update_attempt,
)
from backtester.membership import Membership
from backtester.reporting import file_sha256, git_state
from backtester.runstore import load_run
from backtester.strategy import month_end_dates
from backtester.survivorship import (
    coverage_by_date,
    coverage_by_symbol,
    formatted_gap_table,
    gap_table,
    nonmember_picks,
    plot_v1_v2,
    summary_markdown,
)


def one_time_v1_run(cfg: dict, data_cfg: dict) -> Path:
    """The saved run folder of the one-time out-of-sample run, checked against today's data."""
    ev = cfg["evaluation"]
    log = [e for e in read_log(repo_path(ev["oos_log"])) if e.get("status") == "completed"]
    if not log:
        raise FreezeError(
            "No completed one-time out-of-sample run in the log; run that first "
            "(docs/EVALUATION.md)."
        )
    run_dir = repo_path(cfg["reporting"]["runs_dir"]) / log[0]["run_id"]
    if not run_dir.exists():
        raise FreezeError(f"The one-time out-of-sample run folder {run_dir} is missing.")
    manifest = load_json(run_dir / "manifest.json")
    v1_file = data_files(data_cfg)["clean_prices"]
    if manifest.get("data_sha256", {}).get("clean_prices") != file_sha256(v1_file):
        raise FreezeError(
            f"{v1_file} is not the file the one-time run used (SHA-256 differs); "
            "v1 and v2 would not be comparable."
        )
    meta_path = data_files(data_cfg, "clean_prices_v2")["clean_prices_v2"].with_suffix(".meta.json")
    if not meta_path.exists():
        raise FreezeError(f"{meta_path} not found. Run scripts/clean_v2_data.py first.")
    if load_json(meta_path).get("built_from_v1_clean_prices_sha256") != file_sha256(v1_file):
        raise FreezeError(
            "The v2 price file was built from a different v1 file. Rerun clean_v2_data.py."
        )
    return run_dir


def oos_note(v1_dir: Path) -> str:
    """Note saved with out-of-sample reports: v1 was reused, not re-run."""
    return f"v1 is the saved one-time run {v1_dir.name}; it was not re-run."


def run_v2(
    cfg: dict,
    data_cfg: dict,
    membership: Membership,
    period: Period,
    command: str,
    extra_notes: Sequence[str],
    manifest_extra: Mapping[str, Any] | None,
    allow_oos: bool,
) -> tuple[ExperimentResult, MarketData]:
    """Run the frozen rules on the point-in-time (v2) universe over ``period``."""
    symbols = membership.symbols_between(period.start, period.end)
    market = load_market_data(data_cfg, period, "clean_prices_v2", symbols)
    result = run_momentum_experiment(
        cfg,
        data_cfg,
        market=market,
        period=period,
        name=momentum_name(cfg["momentum"], prefix="surv-v2"),
        command=command,
        extra_notes=extra_notes,
        manifest_extra=manifest_extra,
        allow_out_of_sample=allow_oos,
        universe=membership,
    )
    return result, market


def write_report(
    cfg: dict,
    membership: Membership,
    period: Period,
    market: MarketData,
    v1_dir: Path,
    v2_dir: Path,
    window: str,
    notes: Sequence[str],
) -> Path:
    """Compare the v1 and v2 runs and save the survivorship report folder."""
    v1, v2 = load_run(v1_dir), load_run(v2_dir)
    days = [d for d in market.calendar if period.start <= d <= period.end]
    signal_dates = [d for d in month_end_dates(market.calendar) if period.start <= d <= period.end]
    gaps = gap_table(v1.metrics, v2.metrics)
    by_symbol = coverage_by_symbol(membership, market.prices, days, period.start, period.end)
    by_date = coverage_by_date(membership, market.prices, signal_dates)
    eligible = pd.DataFrame(
        {
            "date": [pd.Timestamp(d).date() for d in v1.rebalances.index],
            "v1_eligible": v1.rebalances["eligible"].to_numpy(),
        }
    ).merge(
        pd.DataFrame(
            {
                "date": [pd.Timestamp(d).date() for d in v2.rebalances.index],
                "v2_eligible": v2.rebalances["eligible"].to_numpy(),
            }
        ),
        on="date",
        how="outer",
    )
    by_date = by_date.merge(eligible, on="date", how="left")
    v1_out = nonmember_picks(v1.rebalances, membership)
    v2_out = nonmember_picks(v2.rebalances, membership)
    if v2_out["non_members"].sum():
        raise AssertionError("a v2 pick was not an index member on its signal date")

    label = f"{window} ({period.start} to {period.end})"
    out = save_summary(
        repo_path(cfg["survivorship"]["reports_dir"]),
        f"survivorship-{window}",
        tables={
            "gap.csv": gaps.drop(columns="kind"),
            "coverage_by_symbol.csv": by_symbol,
            "coverage_by_date.csv": by_date,
            "v1_nonmember_picks.csv": v1_out,
        },
        summary_md=summary_markdown(
            window_label=label,
            v1=v1,
            v2=v2,
            gaps=gaps,
            by_symbol=by_symbol,
            by_date=by_date,
            v1_nonmembers=v1_out,
            notes=notes,
        ),  # fmt: skip
        manifest={
            "window": window,
            "period": {"start": period.start, "end": period.end},
            "v1_run": v1_dir.name,
            "v2_run": v2_dir.name,
            "membership_file": membership.name,
            "membership_coverage_start": membership.coverage_start,
        },
    )
    plot_v1_v2(v1, v2, f"Survivorship bias, {label}: v1 today's list vs v2 point-in-time",
               out / "v1_vs_v2.png")  # fmt: skip
    print(formatted_gap_table(gaps).to_string(index=False))
    none = by_symbol[by_symbol["status"] == "none"]["symbol"].tolist()
    print(f"\nMember-days on signal dates with a price: "
          f"{by_date['members_with_bar'].sum():,} of {by_date['members'].sum():,}")  # fmt: skip
    print(f"Ex-members with no price data: {', '.join(none) or 'none'}")
    print(f"v1 picks that were not index members at the time: "
          f"{v1_out['non_members'].sum()} of {v1_out['picks'].sum()}")  # fmt: skip
    print(f"\nReport: {out}")
    return out


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument("--window", choices=["in-sample", "out-of-sample"], required=True)
    parser.add_argument("--force-rerun", action="store_true", help="out-of-sample again (logged)")
    parser.add_argument("--reason", default="", help="required with --force-rerun (logged)")
    parser.add_argument("--yes", action="store_true", help="skip the typed confirmation")
    parser.add_argument(
        "--rebuild-report",
        metavar="V2_RUN_ID",
        help="out-of-sample only: rebuild the report from a saved v2 run (runs nothing)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    membership = Membership.from_csv(
        repo_path(data_cfg["universe"]["pit_membership_csv"]), name="NIFTY100"
    )
    command = " ".join(["scripts/run_survivorship.py", *sys.argv[1:]])

    if args.window == "in-sample":
        s = cfg["survivorship"]["in_sample"]
        period = Period(*(date.fromisoformat(str(s[k])) for k in ("warmup_start", "start", "end")))
        try:
            check_in_sample(period, date.fromisoformat(str(cfg["in_sample_end"])))
        except Exception as exc:
            return fail(str(exc))
        if period.start < membership.coverage_start:
            return fail(f"Point-in-time membership starts {membership.coverage_start}.")
        market_v1 = load_market_data(data_cfg, period)
        notes = ["Phase 9 survivorship comparison, in-sample window."]
        v1 = run_momentum_experiment(
            cfg, data_cfg, market=market_v1, period=period,
            name=momentum_name(cfg["momentum"], prefix="surv-v1"), command=command,
            extra_notes=notes,
            manifest_extra={"evaluation": {"kind": "survivorship", "universe": "v1"}},
        )  # fmt: skip
        v2, market_v2 = run_v2(
            cfg, data_cfg, membership, period, command, notes,
            {"evaluation": {"kind": "survivorship", "universe": "v2"}}, False,
        )  # fmt: skip
        write_report(cfg, membership, period, market_v2, v1.run_dir, v2.run_dir,
                     "in-sample", [])  # fmt: skip
        return 0

    # ----- out-of-sample: v1 = the saved one-time run, v2 runs once ------------------------
    ev = cfg["evaluation"]
    freeze_path = repo_path(ev["freeze_file"])
    log_path = repo_path(cfg["survivorship"]["oos_log"])
    if not freeze_path.exists():
        return fail(f"No freeze record at {freeze_path}.")
    record = load_json(freeze_path)
    if fingerprint(frozen_rules(cfg)) != record.get("rules_sha256"):
        return fail(
            "Refusing: the rules in the config differ from the frozen rules. v2 must use "
            "exactly the frozen rules to measure bias rather than try new settings."
        )
    try:
        v1_dir = one_time_v1_run(cfg, data_cfg)
    except (FreezeError, FileNotFoundError) as exc:
        return fail(str(exc))
    period = Period.out_of_sample(cfg)
    if args.rebuild_report:
        # The v2 run finished but its report did not (e.g. a crash while plotting). Rebuild it
        # from the saved run; nothing is re-run, so nothing new is logged.
        v2_dir = repo_path(cfg["reporting"]["runs_dir"]) / args.rebuild_report
        if not (v2_dir / "manifest.json").exists():
            return fail(f"No saved run at {v2_dir}.")
        market = load_market_data(
            data_cfg,
            period,
            "clean_prices_v2",
            membership.symbols_between(period.start, period.end),
        )
        write_report(cfg, membership, period, market, v1_dir, v2_dir, "out-of-sample",
                     [oos_note(v1_dir)])  # fmt: skip
        return 0
    if args.force_rerun and not args.reason.strip():
        return fail("--force-rerun needs --reason '...' (it is logged).")
    log = read_log(log_path)
    try:
        check_not_run(log, args.reason if args.force_rerun else None)
    except FreezeError as exc:
        return fail(str(exc).replace("out-of-sample run", "out-of-sample survivorship run"))

    print(f"v1 = the one-time run {v1_dir.name} (not re-run).")
    print(f"v2 = the same frozen rules on point-in-time members, {period.start} to {period.end}.")
    if not args.yes:
        answer = input("This v2 out-of-sample run is logged and meant to happen once. Type RUN: ")
        if answer.strip() != "RUN":
            print("Cancelled; nothing run, nothing logged.")
            return 1

    position = log_attempt(
        log_path,
        {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "status": "started",
            "kind": "survivorship_v2_out_of_sample",
            "rules_sha256": record["rules_sha256"],
            "v1_run": v1_dir.name,
            "git": git_state(),
            "forced": bool(log),
            "reason": args.reason if log else "",
        },
    )
    notes = [
        "Phase 9: v2 (point-in-time) counterpart of the one-time out-of-sample run "
        f"{v1_dir.name}, same frozen rules. A bias measurement, not a re-run of the rules.",
        f"Attempt {position + 1} in {cfg['survivorship']['oos_log']}"
        + (f" (forced: {args.reason})" if log else "")
        + ".",
    ]
    try:
        v2, market = run_v2(
            cfg, data_cfg, membership, period, command, notes,
            {
                "evaluation": {"kind": "survivorship", "universe": "v2", "attempt": position + 1},
                "freeze": {k: record.get(k) for k in ("frozen_at", "rules_sha256", "git")},
                "v1_run": v1_dir.name,
            },
            True,
        )  # fmt: skip
    except BaseException as exc:
        update_attempt(log_path, position, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    update_attempt(
        log_path,
        position,
        status="completed",
        finished_at=datetime.now().isoformat(timespec="seconds"),
        run_id=v2.run_dir.name,
    )
    try:
        write_report(cfg, membership, period, market, v1_dir, v2.run_dir, "out-of-sample",
                     [oos_note(v1_dir)])  # fmt: skip
    except Exception:
        rid = v2.run_dir.name
        print(f"The v2 run is saved ({rid}) but the report failed. Fix the error, then rerun "
              f"with: --window out-of-sample --rebuild-report {rid}", file=sys.stderr)  # fmt: skip
        raise
    print(f"Logged in: {log_path}. Commit it with the run and the report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
