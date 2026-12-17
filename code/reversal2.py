"""Drift vs. jump, round two: four ways to trade the split in a long-only fund.

Reads data/rev_signals_monthly.parquet (from reversal.py) and data/signals_monthly.parquet
(from build_alphas.py), and reloads daily returns for the jump decomposition.

Raw scores (higher = buy), one per stock per month-end:
    drift_jump    smooth_rev - jumpy_rev: last month's move reverses in smooth stocks and
                  continues in jumpy ones (the long-only version of the smooth-minus-jumpy spread)
    rev_tilt      -r1 x (1 - 2 x na_pct): no buckets; fades from full reversal (smoothest)
                  through 0 to full continuation (jumpiest)
    jump_split    J - D, splitting last month's log return r1 = J + D into
                    J = sum of jump-day log returns (|daily log return| > 3 robust sigma, sigma
                        from the stock's trailing 126-day median absolute daily return)
                    D = the rest (drift)
                  Bets that drift reverses and jumps continue. No path area at all.
    smooth_combo  z(smooth winners) + z(drift_jump): 6-month smooth drift continues,
                  1-month smooth drift reverses, in one signal

Run as a SLURM job from this folder (after reversal.py and build_alphas.py):
    sbatch -N1 -c4 --mem=48G -t 01:00:00 -o logs/reversal2_%j.out \
      --wrap "source ../sf-quant/.venv/bin/activate && python reversal2.py"
Writes data/alphas_<signal>_specific.parquet; backtest each with submit_alpha.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from signals import Z_CLIP, to_alpha

NEW_SIGNALS = ["drift_jump", "rev_tilt", "jump_split", "smooth_combo"]
JUMP_K = 3.0           # a jump day moves more than JUMP_K robust sigmas
SIGMA_WINDOW = 126     # trading days for the robust daily sigma


def jump_parts(daily: pl.DataFrame) -> pl.DataFrame:
    """Per stock-month: J = sum of jump-day log returns, n_jump = number of jump days."""
    d = daily.sort("barrid", "date").with_columns(pl.col("return").log1p().alias("lr"))
    d = d.with_columns(
        (1.4826 * pl.col("lr").abs().rolling_median(window_size=SIGMA_WINDOW, min_samples=40).over("barrid")).alias("sig")
    ).with_columns(
        (pl.col("sig").is_not_null() & (pl.col("sig") > 0) & (pl.col("lr").abs() > JUMP_K * pl.col("sig"))).alias("jump")
    )
    return d.group_by("barrid", pl.col("date").dt.truncate("1mo").alias("month")).agg(
        pl.col("lr").filter(pl.col("jump")).sum().alias("J"),
        pl.col("jump").sum().cast(pl.Int32).alias("n_jump"),
    )


def zc(c: str) -> pl.Expr:
    return ((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).over("date").clip(-Z_CLIP, Z_CLIP)


def add_signals(rev: pl.DataFrame, jumps: pl.DataFrame, sw: pl.DataFrame) -> pl.DataFrame:
    rev = (rev.join(jumps, on=["barrid", "month"], how="left")
              .with_columns(pl.col("J").fill_null(0.0), pl.col("n_jump").fill_null(0))
              .join(sw, on=["date", "barrid"], how="left")
              .with_columns(pl.col("smooth_winner").fill_null(0.0)))
    rev = rev.with_columns(
        (pl.col("smooth_rev") - pl.col("jumpy_rev")).alias("drift_jump"),
        (-pl.col("r1") * (1 - 2 * pl.col("na_pct"))).alias("rev_tilt"),
        (2 * pl.col("J") - pl.col("r1")).alias("jump_split"),            # J - D, with D = r1 - J
    )
    return rev.with_columns((zc("smooth_winner") + zc("drift_jump")).alias("smooth_combo"))


def report(rev: pl.DataFrame) -> None:
    print(f"stock-months with at least one jump day: {(rev['n_jump'] > 0).mean():.1%}")
    c = rev.group_by("date").agg(pl.corr("smooth_winner", "drift_jump").alias("c"))["c"].mean()
    print(f"avg monthly correlation, smooth winners vs drift_jump: {c:.3f}")
    ev = rev.drop_nulls("next_ret")
    rows = []
    for name in ["rev1", "smooth_rev", "jumpy_rev"] + NEW_SIGNALS:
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
    p.add_argument("--data", default="data")
    a = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    from build_alphas import load_daily

    data = Path(a.data)
    rev = pl.read_parquet(data / "rev_signals_monthly.parquet")
    sw = pl.read_parquet(data / "signals_monthly.parquet").select("date", "barrid", "smooth_winner")
    daily, _ = load_daily(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end))
    rev = add_signals(rev, jump_parts(daily), sw)
    report(rev)
    for name in NEW_SIGNALS:
        al = to_alpha(rev, name, "specific")
        al.write_parquet(data / f"alphas_{name}_specific.parquet")
        print(f"alphas_{name}_specific: {al.height:,} rows")


if __name__ == "__main__":
    main()
