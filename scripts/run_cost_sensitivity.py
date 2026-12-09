"""Phase 8 cost sensitivity: the main rules with costs x1 and x2 (config), in-sample.

Usage (from the repo root):
    uv run python scripts/run_cost_sensitivity.py

Multipliers come from `cost_sensitivity` in config/backtest.yaml. "x2" doubles every fee rate
and flat rupee amount and (by default) slippage; the GST rate is not doubled because GST is a
percentage of fees that have already doubled (backtester.experiment.scale_costs). The
equal-weight benchmark pays the same scaled costs, so the gap between them stays fair.

Output: one run folder per multiplier in runs/ (named costs-x<k>-momentum-...), and a summary
in reports/evaluation/<timestamp>_cost-sensitivity/ (costs.csv, costs.png, summary.md).
In-sample only, like every Phase 8 tool except the one-time out-of-sample run.
"""

import argparse
import sys
from datetime import date

from backtester.config import load_config, repo_path
from backtester.evaluation import cost_table, markdown_table, pct, plot_costs, run_ids, save_summary
from backtester.experiment import (
    OutOfSampleError,
    Period,
    check_in_sample,
    fail,
    load_market_data,
    momentum_name,
    run_momentum_experiment,
    scale_costs,
)


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    period = Period.in_sample(cfg)
    try:
        check_in_sample(period, date.fromisoformat(str(cfg["in_sample_end"])))
        market = load_market_data(data_cfg, period)
    except (OutOfSampleError, FileNotFoundError) as exc:
        return fail(str(exc))

    sens = cfg["cost_sensitivity"]
    scale_slip = bool(sens["scale_slippage"])
    results = {}
    for k in [float(x) for x in sens["multipliers"]]:
        print(f"costs x{k:g} ...", flush=True)
        results[k] = run_momentum_experiment(
            cfg,
            data_cfg,
            market=market,
            period=period,
            execution=scale_costs(cfg["execution"], k, scale_slip),
            name=momentum_name(cfg["momentum"], prefix=f"costs-x{k:g}"),
            command=" ".join(["scripts/run_cost_sensitivity.py", *sys.argv[1:]]),
            extra_notes=[
                f"Cost sensitivity run: every fee x{k:g}"
                + (f", slippage x{k:g}" if scale_slip else "")
                + " (GST rate unchanged; GST paid scales with the fees)."
            ],
            manifest_extra={"evaluation": {"kind": "cost_sensitivity", "multiplier": k}},
        )

    table = cost_table(results)
    shown = table.assign(
        costs=[f"x{k:g}" for k in table["cost_multiplier"]],
        CAGR=table["cagr"].map(pct),
        Sharpe=table["sharpe"].map("{:.2f}".format),
        cost_drag=table["annual_cost_drag"].map(lambda x: f"{x:.2%}"),
        total_costs=table["total_costs"].map("₹{:,.0f}".format),
        EW_CAGR=table["ew_cagr"].map(pct),
        vs_EW=table["cagr_minus_ew"].map(lambda x: pct(x, signed=True)),
    )[["costs", "CAGR", "Sharpe", "cost_drag", "total_costs", "EW_CAGR", "vs_EW"]]
    first = next(iter(results.values()))
    p = first.period
    lines = [
        f"# Cost sensitivity, in-sample {p.start} to {p.end}",
        "",
        f"Main rules ({first.labels['strategy']}), {first.universe_size} stocks. Cost rates "
        "are PLACEHOLDERS (docs/COSTS.md); slippage "
        + ("scaled with them." if scale_slip else "kept at the config value."),
        "",
        markdown_table(shown),
        "",
    ]
    if "cagr_change_vs_1x" in table:
        for _, row in table[table["cost_multiplier"] != 1.0].iterrows():
            lines.append(
                f"- Costs x{row['cost_multiplier']:g}: CAGR changes by "
                f"{pct(row['cagr_change_vs_1x'], signed=True)} vs x1; Sharpe by "
                f"{row['sharpe_change_vs_1x']:+.2f}."
            )
    lines += ["", "Run folders: " + ", ".join(run_ids(list(results.values()))), ""]
    out = save_summary(
        repo_path(cfg["evaluation"]["reports_dir"]),
        "cost-sensitivity",
        tables={"costs.csv": table},
        summary_md="\n".join(lines),
        manifest={
            "period": {"start": str(p.start), "end": str(p.end)},
            "cost_sensitivity": sens,
            "runs": run_ids(list(results.values())),
        },
    )
    plot_costs(table, f"Cost sensitivity, {p.start.year}-{p.end.year} (in-sample)",
               out / "costs.png")  # fmt: skip
    print()
    print(shown.to_string(index=False))
    print(f"Saved summary: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
