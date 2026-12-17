"""Equal-alpha combination with the fund's current signals (train or test set, from the input file name).

    python combine.py data/alphas_sw_orth_monthly_test.parquet --name sw_orth

Builds two alpha files on the same rebalance dates and stocks as our file:
    data/alphas_fund5_<freq>_<period>.parquet            average alpha of the fund's 5 current signals
    data/alphas_fund5_plus_<name>_<freq>_<period>.parquet average of those 5 and ours (6 equal weights)
Fund signals: momentum, barra_momentum, reversal, barra_reversal, ivol (beta is no longer used).
A stock missing a fund signal on a date counts as 0 (neutral) for that signal.
Every alpha already follows alpha = IC * sigma * z, so averaging alphas = equal weight per signal.
Backtest both with submit_alpha.py; compare with report.py.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
FUND = ["momentum", "barra_momentum", "reversal", "barra_reversal", "ivol"]


def fund_alpha_dir() -> Path:
    root = os.path.expanduser(os.path.expandvars(os.environ.get("ROOT", "~")))
    return Path(root) / "groups" / "grp_quant" / "database" / os.environ.get("DATABASE", "production") / "alphas"


def combine(ours: pl.DataFrame, fund: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    wide = fund.pivot(on="signal_name", index=["date", "barrid"], values="alpha")
    for s in FUND:
        if s not in wide.columns:
            wide = wide.with_columns(pl.lit(None, pl.Float64).alias(s))
    base = (ours.join(wide.select("date", "barrid", *FUND), on=["date", "barrid"], how="left")
                .with_columns([pl.col(s).fill_null(0.0) for s in FUND]))
    keep = ["date", "barrid", "alpha", "predicted_beta", "benchmark_weight"]
    f5 = base.with_columns((pl.sum_horizontal(FUND) / len(FUND)).alias("alpha")).select(keep)
    f6 = base.with_columns(((pl.sum_horizontal(FUND) + pl.col("alpha")) / (len(FUND) + 1)).alias("alpha")).select(keep)
    return f5.sort("date", "barrid"), f6.sort("date", "barrid")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ours", help="our alpha file, e.g. data/alphas_sw_orth_monthly_test.parquet")
    p.add_argument("--name", default="sw_orth")
    a = p.parse_args()
    load_dotenv(HERE / ".env")

    ours = pl.read_parquet(a.ours)
    freq = next((f for f in ["monthly", "weekly", "daily"] if f in Path(a.ours).stem), "monthly")
    period = "train" if Path(a.ours).stem.endswith("_train") else "test"
    dates = ours["date"].unique().to_list()
    files = sorted(str(f) for f in fund_alpha_dir().glob("alphas_[0-9]*.parquet"))
    fund = (pl.scan_parquet(files).filter(pl.col("date").is_in(dates), pl.col("signal_name").is_in(FUND))
              .select("date", "barrid", "signal_name", "alpha").collect())

    print("Scale check, average cross-sectional std of alpha per date (should be similar):")
    print(f"  ours ({a.name}): {ours.group_by('date').agg(pl.col('alpha').std())['alpha'].mean():.4f}")
    for s in FUND:
        x = fund.filter(pl.col("signal_name") == s)
        sd = x.group_by("date").agg(pl.col("alpha").std())["alpha"].mean() if x.height else float("nan")
        cov = x.join(ours.select("date", "barrid"), on=["date", "barrid"]).height / ours.height
        print(f"  {s:15s} {sd:.4f}   covers {cov:.0%} of our stock-dates")

    f5, f6 = combine(ours, fund)
    out5 = HERE / "data" / f"alphas_fund5_{freq}_{period}.parquet"
    out6 = HERE / "data" / f"alphas_fund5_plus_{a.name}_{freq}_{period}.parquet"
    f5.write_parquet(out5); f6.write_parquet(out6)
    c = f5.join(f6, on=["date", "barrid"], suffix="_6").group_by("date").agg(pl.corr("alpha", "alpha_6"))["alpha"].mean()
    print(f"\nwrote {out5.name} and {out6.name} ({f5.height:,} rows, {f5['date'].n_unique()} dates)")
    print(f"average correlation between the two combined alphas: {c:.3f}")


if __name__ == "__main__":
    main()
