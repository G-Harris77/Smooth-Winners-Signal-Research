"""1-month reversal, split by path smoothness: build month-end alpha files.

Same pipeline as build_alphas.py, but the formation window is the LAST MONTH only:
    r1  = last month's log return
    NA1 = last month's chord area / |r1|        (low = smooth drift, high = jumpy)

Dividing by |r1| makes NA1 huge for stocks that barely moved, so "jumpy" would mostly
mean "flat". To avoid that, smoothness is ranked WITHIN each return quintile
(conditional sort): a smooth loser is smooth compared with other losers.

Raw scores (higher = buy), one per stock per month-end:
    rev1           -r1                                    plain short-term reversal (baseline)
    smooth_rev     -r1 standardized within the smoothest 20%, 0 elsewhere
    jumpy_rev      -r1 standardized within the jumpiest 20%, 0 elsewhere
    smooth_losers  1 if bottom 20% by r1 and the smoother half of those losers, else 0
    jumpy_losers   1 if bottom 20% by r1 and the jumpier half of those losers, else 0
    drift_jump     smooth_rev - jumpy_rev: buy smooth losers / short jumpy losers (needs shorting
                   to capture fully)

--skip-last-day forms every score through the day BEFORE the month-end rebalance (the
rebalance date and holding period are unchanged). If results survive, bid-ask bounce on the
last close is not what drives them. Files then get a "_skip" tag:
data/alphas_<signal>_skip_specific.parquet.

Run as a SLURM job from this folder:
    sbatch -N1 -c4 --mem=32G -t 00:45:00 -o logs/reversal_%j.out \
      --wrap "source ../sf-quant/.venv/bin/activate && python reversal.py"
    (add --skip-last-day for the bid-ask bounce check)
Writes data/alphas_<signal>_specific.parquet; backtest each with submit_alpha.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from signals import BUCKET, monthly_chord_table, to_alpha

REV_SIGNALS = ["rev1", "smooth_rev", "jumpy_rev", "smooth_losers", "jumpy_losers", "drift_jump"]
MIN_DAYS = 15          # trading days needed in the formation month


def month_end_reversal(daily: pl.DataFrame, price_filter: float | None = 5.0,
                       skip_last_day: bool = False) -> pl.DataFrame:
    month = pl.col("date").dt.truncate("1mo").alias("month")
    rebal = daily.group_by(month).agg(pl.col("date").max().alias("rebalance"))     # true month-ends
    src = (daily.join(rebal.select(pl.col("rebalance").alias("date")), on="date", how="anti")
           if skip_last_day else daily)                                           # drop each month's last day
    m = monthly_chord_table(src).with_columns(
        (pl.col("ret_m") + 1).log().alias("r1"),
        pl.col("ret_m").shift(-1).over("barrid").alias("next_ret"),        # evaluation only
        pl.col("month").shift(-1).over("barrid").alias("next_month"),
    )
    form_ends = src.group_by(month).agg(pl.col("date").max().alias("form_end"))
    s = (
        m.join(form_ends, on="month")
        .filter(pl.col("last_date") == pl.col("form_end"))                 # traded on the last formation day
        .join(rebal, on="month")
        .rename({"rebalance": "date"})                                      # trade on the true month-end
    )
    if skip_last_day:
        # the stock must also trade on the rebalance date itself (the optimizer needs its risk-model
        # data that day); take price, risk and beta from that date, as the optimizer does
        s = s.drop("price", "specific_risk", "predicted_beta").join(
            daily.select("date", "barrid", "price", "specific_risk", "predicted_beta"),
            on=["date", "barrid"], how="inner")
    s = (
        s.filter(
            pl.col("n") >= MIN_DAYS,
            pl.col("specific_risk").is_not_null() & (pl.col("specific_risk") > 0),
            pl.col("predicted_beta").is_not_null(),
        )
        .with_columns(
            (pl.col("area_m") / pl.col("r1").abs()).alias("NA1"),
            pl.when(pl.col("next_month") == pl.col("month").dt.offset_by("1mo")).then(pl.col("next_ret")).alias("next_ret"),
        )
        .filter(pl.col("NA1").is_finite())
    )
    if price_filter is not None:
        s = s.filter(pl.col("price") > price_filter)

    pct = lambda c, over: (pl.col(c).rank("average").over(over) - 1) / (pl.len().over(over) - 1).clip(lower_bound=1)
    s = s.with_columns(pct("r1", "date").alias("ret_pct"))
    s = s.with_columns((pl.col("ret_pct") * 5).floor().clip(0, 4).cast(pl.Int8).add(1).alias("ret_q"))
    s = s.with_columns(pct("NA1", ["date", "ret_q"]).alias("na_pct"))          # smoothness vs. similar movers
    s = s.with_columns(
        pl.when(pl.col("na_pct") <= BUCKET).then(pl.lit("smooth"))
        .when(pl.col("na_pct") >= 1 - BUCKET).then(pl.lit("jumpy"))
        .otherwise(pl.lit("mid")).alias("bucket"),
        (pl.col("na_pct") * 5).floor().clip(0, 4).cast(pl.Int8).add(1).alias("na_q"),
    )
    neg = -pl.col("r1")
    z_in = ((neg - neg.mean()) / neg.std()).over("date", "bucket")
    loser = pl.col("ret_pct") <= BUCKET
    s = s.with_columns(
        neg.alias("rev1"),
        pl.when(pl.col("bucket") == "smooth").then(z_in).otherwise(0.0).alias("smooth_rev"),
        pl.when(pl.col("bucket") == "jumpy").then(z_in).otherwise(0.0).alias("jumpy_rev"),
        (loser & (pl.col("na_pct") <= 0.5)).cast(pl.Float64).alias("smooth_losers"),
        (loser & (pl.col("na_pct") > 0.5)).cast(pl.Float64).alias("jumpy_losers"),
    )
    return s.with_columns((pl.col("smooth_rev") - pl.col("jumpy_rev")).alias("drift_jump"))


def report(sig: pl.DataFrame) -> None:
    ev = sig.drop_nulls("next_ret")
    print("\nMean next-month return (%), rows = last month's return quintile (1 = losers),")
    print("columns = smoothness quintile within that row (1 = smoothest, 5 = jumpiest):")
    cell = (ev.group_by("date", "ret_q", "na_q").agg(pl.col("next_ret").mean())
              .group_by("ret_q", "na_q").agg((pl.col("next_ret").mean() * 100).alias("r"))
              .pivot(on="na_q", index="ret_q", values="r", sort_columns=True).sort("ret_q"))
    with pl.Config(float_precision=2, tbl_width_chars=200):
        print(cell)
    rows = []
    for name in REV_SIGNALS:
        ic = (ev.group_by("date").agg(pl.corr(name, "next_ret", method="spearman").alias("ic"))["ic"]
                .fill_nan(None).drop_nulls().to_numpy())
        rows.append({"signal": name, "mean_rank_IC": ic.mean(),
                     "t_stat": ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)), "months": len(ic)})
    print("\nMonthly rank IC vs next-month return:")
    with pl.Config(float_precision=3):
        print(pl.DataFrame(rows))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2000-01-01")
    p.add_argument("--end", default=dt.date.today().isoformat())
    p.add_argument("--out", default="data")
    p.add_argument("--skip-last-day", action="store_true", help="form scores through the day before month-end")
    a = p.parse_args()
    tag = "_skip" if a.skip_last_day else ""

    from dotenv import load_dotenv
    load_dotenv()
    from build_alphas import load_daily

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    daily, bench = load_daily(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end))
    print(f"loaded {daily.height:,} stock-days, {daily['barrid'].n_unique():,} stocks")
    sig = month_end_reversal(daily, skip_last_day=a.skip_last_day)
    sig = sig.join(bench, on=["date", "barrid"], how="left").with_columns(pl.col("benchmark_weight").fill_null(0.0))
    sig.write_parquet(out / f"rev_signals_monthly{tag}.parquet")

    per = sig.group_by("date").agg(pl.len().alias("n"), pl.col("smooth_losers").sum().alias("sl"),
                                   pl.col("jumpy_losers").sum().alias("jl"))
    print(f"month-ends: {per.height}; stocks per month median {per['n'].median():.0f}; "
          f"smooth losers {per['sl'].median():.0f}, jumpy losers {per['jl'].median():.0f} per month")
    print(sig.select(pl.corr("NA1", pl.col("r1").abs(), method="spearman").alias("NA1_vs_abs_r1"),
                     pl.corr("na_pct", pl.col("r1").abs(), method="spearman").alias("cond_NA_vs_abs_r1")))
    report(sig)

    for name in REV_SIGNALS:
        al = to_alpha(sig, name, "specific")
        al.write_parquet(out / f"alphas_{name}{tag}_specific.parquet")
        print(f"alphas_{name}{tag}_specific: {al.height:,} rows")
    print(f"\nWrote files to {out.resolve()}")


if __name__ == "__main__":
    main()
