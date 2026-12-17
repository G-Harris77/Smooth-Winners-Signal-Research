"""Build month-end alpha files for the fund's dynamic backtester.

Run on the supercomputer through SLURM (see run_build.sh), from this folder:
    sbatch --mail-user=$BYU_EMAIL run_build.sh
or for a quick check on a short window:
    python build_alphas.py --start 2015-01-01 --end 2016-12-31

Writes data/alphas_<signal>_<sigma>.parquet (date, barrid, alpha, predicted_beta,
benchmark_weight), month-end dates only, plus data/signals_monthly.parquet, and prints
sanity checks and monthly rank ICs.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from signals import SIGNALS, month_end_signals, to_alpha


def load_daily(start: dt.date, end: dt.date) -> pl.DataFrame:
    import sf_quant.data as sfd

    daily = (
        sfd.load_assets(
            start=start, end=end, in_universe=True,
            columns=["date", "barrid", "price", "return", "specific_risk", "predicted_beta"],
        )
        .with_columns(pl.col("return", "specific_risk").truediv(100))    # percent -> decimal
        .filter(pl.col("return").is_not_null())
    )
    bench = sfd.load_benchmark(start=start, end=end).select("date", "barrid", pl.col("weight").alias("benchmark_weight"))
    return daily, bench


def ic_report(sig: pl.DataFrame) -> None:
    rows = []
    for name in SIGNALS:
        ic = (sig.drop_nulls("next_ret").group_by("date")
                 .agg(pl.corr(name, "next_ret", method="spearman").alias("ic"))["ic"]
                 .fill_nan(None).drop_nulls().to_numpy())
        rows.append({"signal": name, "mean_rank_IC": ic.mean(),
                     "t_stat": ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)), "months": len(ic)})
    with pl.Config(float_precision=3):
        print(pl.DataFrame(rows))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2000-01-01", help="first date loaded (needs ~6 months of warm-up)")
    p.add_argument("--end", default=dt.date.today().isoformat())
    p.add_argument("--sigma", nargs="+", default=["specific", "common"], choices=["specific", "common"])
    p.add_argument("--no-price-filter", action="store_true", help="drop the fund's $5 price filter")
    p.add_argument("--out", default="data")
    a = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    daily, bench = load_daily(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end))
    print(f"loaded {daily.height:,} stock-days, {daily['barrid'].n_unique():,} stocks")
    sig = month_end_signals(daily, price_filter=None if a.no_price_filter else 5.0)
    sig = sig.join(bench, on=["date", "barrid"], how="left").with_columns(pl.col("benchmark_weight").fill_null(0.0))
    sig.write_parquet(out / "signals_monthly.parquet")

    per = sig.group_by("date").agg(pl.len().alias("n"), pl.col("smooth_winner").sum().alias("held"),
                                   pl.col("benchmark_weight").sum().alias("bw"))
    print(f"month-ends: {per.height} ({sig['date'].min()} to {sig['date'].max()})")
    print(f"stocks per month-end: median {per['n'].median():.0f}; smooth winners per month: median {per['held'].median():.0f}")
    print(f"benchmark weight covered by eligible stocks: median {per['bw'].median():.1%}")
    print(sig.select(pl.corr("NA", "specific_risk", method="spearman").alias("NA_vs_specific_risk"),
                     pl.corr("NA", pl.col("pret").abs(), method="spearman").alias("NA_vs_absPRET")))
    print("\nMonthly rank IC vs next-month return (raw signals):")
    ic_report(sig)

    for name in SIGNALS:
        for sigma in a.sigma:
            al = to_alpha(sig, name, sigma)
            al.write_parquet(out / f"alphas_{name}_{sigma}.parquet")
            print(f"alphas_{name}_{sigma}: {al.height:,} rows, alpha std {al['alpha'].std():.4f}")
    print(f"\nWrote files to {out.resolve()}")


if __name__ == "__main__":
    main()
