"""Monthly / weekly / daily alpha files from a month-end signal (held between month-ends).

The signal is formed at each month-end exactly as in the monthly research. For weekly and
daily rebalancing, the latest month-end z-score is held and re-applied on every rebalance
date with that day's specific risk, beta and benchmark weight (alpha = IC * z * sigma_t).
Only stocks in the universe on the rebalance date are included, since the optimizer needs
their risk-model data that day. Monthly = month-end dates only (same portfolios as before).

    python build_freq.py data/alphas_smooth_winner_specific.parquet --name sw
    python build_freq.py data/<orthogonalized alpha file> --name sw_orth
writes data/alphas_<name>_<freq>_<period>.parquet for freq in monthly, weekly, daily.
    --period train (default): 2000-01-01 to 2019-12-31
    --period test:            2020-01-01 to 2025-12-31   (only after choosing a version)

Run as a SLURM job (loads daily data):
    sbatch -N1 -c4 --mem=48G -t 01:00:00 -o logs/build_freq_%j.out \\
      --wrap "source ../sf-quant/.venv/bin/activate && python build_freq.py <file> --name <name>"
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import polars as pl

from signals import IC

HERE = Path(__file__).resolve().parent
PERIODS = {"train": ("2000-01-01", "2019-12-31"), "test": ("2020-01-01", "2025-12-31")}
FREQS = ["monthly", "weekly", "daily"]


def month_end_z(alpha_file: Path, sig: pl.DataFrame) -> pl.DataFrame:
    """Recover each month-end z-score: alpha = IC * z * sigma(month-end)."""
    al = pl.read_parquet(alpha_file).select("date", "barrid", "alpha")
    return (al.join(sig.select("date", "barrid", "specific_risk"), on=["date", "barrid"], how="inner")
              .with_columns((pl.col("alpha") / (IC * pl.col("specific_risk"))).alias("z"))
              .select(pl.col("date").alias("signal_date"), "barrid", "z")
              .filter(pl.col("z").is_finite()))


def rebalance_dates(days: pl.Series, freq: str) -> pl.Series:
    d = pl.DataFrame({"date": days.unique().sort()})
    if freq == "daily":
        return d["date"]
    unit = {"weekly": "1w", "monthly": "1mo"}[freq]
    return d.group_by(pl.col("date").dt.truncate(unit).alias("p")).agg(pl.col("date").max())["date"].sort()


def held_alphas(z: pl.DataFrame, daily: pl.DataFrame, bench: pl.DataFrame, dates: pl.Series) -> pl.DataFrame:
    """Alphas on each rebalance date from the latest month-end z (stocks in that day's universe)."""
    me = z.select("signal_date").unique().sort("signal_date")
    cal = (pl.DataFrame({"date": dates}).sort("date")
             .join_asof(me, left_on="date", right_on="signal_date", strategy="backward")
             .drop_nulls("signal_date"))                                     # latest month-end signal
    day = daily.join(cal, on="date", how="inner")                            # universe on each rebalance date
    return (day.join(z, on=["signal_date", "barrid"], how="inner")
               .filter(pl.col("specific_risk") > 0, pl.col("predicted_beta").is_not_null())
               .with_columns((IC * pl.col("z") * pl.col("specific_risk")).alias("alpha"))
               .filter(pl.col("alpha").is_finite())
               .join(bench, on=["date", "barrid"], how="left")
               .with_columns(pl.col("benchmark_weight").fill_null(0.0))
               .select("date", "barrid", "alpha", "predicted_beta", "benchmark_weight")
               .sort("date", "barrid"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("alpha_file", help="month-end alpha file (from build_alphas.py or compare_signals.py)")
    p.add_argument("--name", required=True, help="short name used in output files, e.g. sw or sw_orth")
    p.add_argument("--period", default="train", choices=list(PERIODS))
    a = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    import sf_quant.data as sfd

    start, end = (dt.date.fromisoformat(x) for x in PERIODS[a.period])
    sig = pl.read_parquet(HERE / "data" / "signals_monthly.parquet")
    z = month_end_z(Path(a.alpha_file), sig).filter(pl.col("signal_date") <= end)
    daily = (sfd.load_assets(start=start, end=end, in_universe=True,
                             columns=["date", "barrid", "specific_risk", "predicted_beta"])
               .with_columns(pl.col("specific_risk") / 100))
    bench = sfd.load_benchmark(start=start, end=end).select("date", "barrid", pl.col("weight").alias("benchmark_weight"))
    for freq in FREQS:
        out = held_alphas(z, daily, bench, rebalance_dates(daily["date"], freq))
        f = HERE / "data" / f"alphas_{a.name}_{freq}_{a.period}.parquet"
        out.write_parquet(f)
        print(f"{f.name}: {out['date'].n_unique():,} rebalance dates, {out.height:,} rows, "
              f"{out['date'].min()} to {out['date'].max()}, median {out.group_by('date').len()['len'].median():.0f} stocks/date")


if __name__ == "__main__":
    main()
