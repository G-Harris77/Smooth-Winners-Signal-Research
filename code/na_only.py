"""Smoothness alone: continuous scores from normalized area (NA), every stock, no bins.

Reads data/signals_monthly.parquet (from build_alphas.py). Raw scores (higher = buy):
    na_only   -(NA percentile) across all stocks: lower NA = smoother = higher score.
              Because NA = area / |6-month return|, low NA also means a big move in either
              direction (big winners AND big losers), so this mixes smoothness with move size.
    na_cond   -(NA percentile among stocks with similar |6-month return|): stocks are split
              into |return| quintiles each month and NA is ranked within each, so the score is
              smoothness with move size held fixed.
Ranks (not raw NA) keep near-zero-return stocks, whose NA is enormous, from dominating.

Light (reads one monthly file); run from this folder:
    python na_only.py
Writes data/alphas_na_only_specific.parquet and data/alphas_na_cond_specific.parquet;
backtest each with submit_alpha.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from signals import to_alpha

HERE = Path(__file__).resolve().parent


def add_scores(sig: pl.DataFrame) -> pl.DataFrame:
    pct = lambda c, over: (pl.col(c).rank("average").over(over) - 1) / (pl.len().over(over) - 1).clip(lower_bound=1)
    sig = sig.with_columns(pl.col("pret").abs().alias("abs_pret"))
    sig = sig.with_columns(pct("abs_pret", "date").alias("abs_pct"))
    sig = sig.with_columns((pl.col("abs_pct") * 5).floor().clip(0, 4).cast(pl.Int8).alias("abs_q"))
    return sig.with_columns(
        (-pct("NA", "date")).alias("na_only"),
        (-pct("NA", ["date", "abs_q"])).alias("na_cond"),
    )


def main() -> None:
    sig = add_scores(pl.read_parquet(HERE / "data" / "signals_monthly.parquet"))
    cols = ["na_only", "na_cond", "smooth_winner", "mom6"]
    print("Average monthly correlation (Spearman) between scores:")
    rows = []
    for a in ["na_only", "na_cond"]:
        r = {"score": a}
        for b in ["abs_pret", "pret", "smooth_winner", "mom6"]:
            r[b] = sig.group_by("date").agg(pl.corr(a, b, method="spearman").alias("c"))["c"].fill_nan(None).mean()
        rows.append(r)
    with pl.Config(float_precision=2):
        print(pl.DataFrame(rows))

    ev = sig.drop_nulls("next_ret")
    rows = []
    for name in cols:
        ic = (ev.group_by("date").agg(pl.corr(name, "next_ret", method="spearman").alias("ic"))["ic"]
                .fill_nan(None).drop_nulls().to_numpy())
        rows.append({"signal": name, "mean_rank_IC": ic.mean(),
                     "t_stat": ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)), "months": len(ic)})
    print("\nMonthly rank IC vs next-month return:")
    with pl.Config(float_precision=3):
        print(pl.DataFrame(rows))

    for name in ["na_only", "na_cond"]:
        al = to_alpha(sig, name, "specific")
        al.write_parquet(HERE / "data" / f"alphas_{name}_specific.parquet")
        print(f"alphas_{name}_specific: {al.height:,} rows")


if __name__ == "__main__":
    main()
