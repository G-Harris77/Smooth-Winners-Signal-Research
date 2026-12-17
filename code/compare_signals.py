"""How different is the smooth-winner signal from the fund's existing signals?

1. Correlation: each month-end, correlate our z-scores with each fund signal's z-scores
   across stocks; report the average over months.
2. Orthogonalize (--signal, default smooth_winner; --against picks fund signals, default all):
   each month-end, regress our (clipped) z on all fund signals' z across
   stocks and keep the residual, the part the fund's signals can't explain. The residual
   is re-standardized and written as a Grinold-Kahn alpha file to backtest like signal A:
       data/alphas_<signal>_specific_orth.parquet

Fund alphas are alpha = IC * specific_risk * z, so each is converted back to a z-score
(alpha / specific_risk, standardized by month-end). Stocks a fund signal doesn't cover get 0.

Run as a SLURM job from this folder (reads all fund alpha files):
    sbatch -N1 -c4 --mem=32G -t 00:30:00 -o logs/compare_%j.out \
      --wrap "source ../sf-quant/.venv/bin/activate && python compare_signals.py"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl
from dotenv import load_dotenv

from na_only import add_scores
from signals import IC, SIGNALS, Z_CLIP

ALL_SIGNALS = SIGNALS + ["na_only", "na_cond"]

HERE = Path(__file__).resolve().parent


def zs(c: str) -> pl.Expr:
    return ((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).over("date")


def fund_alpha_dir() -> Path:
    root = os.path.expanduser(os.path.expandvars(os.environ.get("ROOT", "~")))
    return Path(root) / "groups" / "grp_quant" / "database" / os.environ.get("DATABASE", "production") / "alphas"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--signal", default="smooth_winner", choices=ALL_SIGNALS, help="signal to orthogonalize")
    p.add_argument("--against", nargs="+", default=None,
                   help="fund signals to remove, e.g. --against ivol (default: all of them)")
    p.add_argument("--alphas-dir", default=None, help="fund alpha folder (default from ROOT/DATABASE)")
    a = p.parse_args()
    load_dotenv(HERE / ".env")

    sig = add_scores(pl.read_parquet(HERE / "data" / "signals_monthly.parquet"))
    dates = sig["date"].unique().to_list()

    adir = Path(a.alphas_dir) if a.alphas_dir else fund_alpha_dir()
    files = sorted(str(f) for f in adir.glob("alphas_[0-9]*.parquet"))
    if not files:
        raise FileNotFoundError(f"no alphas_<year>.parquet files in {adir}")
    fund = (
        pl.scan_parquet(files)
        .filter(pl.col("date").is_in(dates))
        .select("date", "barrid", "signal_name", "alpha")
        .collect()
        .join(sig.select("date", "barrid", "specific_risk"), on=["date", "barrid"], how="inner")
        .with_columns((pl.col("alpha") / pl.col("specific_risk")).alias("fz"))
        .with_columns(((pl.col("fz") - pl.col("fz").mean()) / pl.col("fz").std()).over("date", "signal_name").alias("fz"))
    )
    names = sorted(fund["signal_name"].unique().to_list())
    if a.against:
        missing = sorted(set(a.against) - set(names))
        if missing:
            raise ValueError(f"not fund signals: {missing}; available: {names}")
        fund = fund.filter(pl.col("signal_name").is_in(a.against))
        names = sorted(a.against)
    wide = fund.pivot(on="signal_name", index=["date", "barrid"], values="fz")
    fcols = [f"f_{n}" for n in names]
    wide = wide.rename(dict(zip(names, fcols)))

    panel = sig.join(wide, on=["date", "barrid"], how="left")
    cover = panel.select([pl.col(c).is_not_null().mean().alias(n) for c, n in zip(fcols, names)])
    print(f"fund signals: {names}")
    print(f"month-ends: {panel['date'].n_unique()}  |  share of our stocks covered by each fund signal:")
    with pl.Config(float_precision=3, tbl_width_chars=200):
        print(cover)
    panel = panel.with_columns([pl.col(c).fill_null(0.0) for c in fcols])
    ours = [f"z_{s}" for s in ALL_SIGNALS]
    panel = panel.with_columns([zs(s).alias(f"z_{s}") for s in ALL_SIGNALS])

    # 1. average cross-sectional correlations
    def corr_table(rows: list[str], cols: list[str], labels: list[str]) -> pl.DataFrame:
        out = []
        for r in rows:
            per = panel.group_by("date").agg([pl.corr(r, c).alias(l) for c, l in zip(cols, labels)])
            out.append({"signal": r.removeprefix("z_").removeprefix("f_"),
                        **{l: per[l].fill_nan(None).mean() for l in labels}})
        return pl.DataFrame(out)

    with pl.Config(float_precision=2, tbl_width_chars=200, tbl_cols=20):
        print("\n1. Average monthly cross-sectional correlation, our signals vs fund signals:")
        print(corr_table(ours, fcols, names))
        print("\n   For context, fund signals vs each other:")
        print(corr_table(fcols, fcols, names))

    # 2. orthogonalize the chosen signal against all fund signals, month by month
    y = f"z_{a.signal}"
    parts, coefs, r2s = [], [], []
    for (_, ), g in panel.with_columns(pl.col(y).clip(-Z_CLIP, Z_CLIP)).group_by(["date"], maintain_order=True):
        Y = g[y].to_numpy()
        X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy() for c in fcols])
        b, *_ = np.linalg.lstsq(X, Y, rcond=None)
        res = Y - X @ b
        r2s.append(1 - res.var() / Y.var() if Y.var() > 0 else np.nan)
        coefs.append(b[1:])
        parts.append(g.select("date", "barrid", "specific_risk", "predicted_beta", "benchmark_weight", y)
                      .with_columns(pl.Series("resid", res)))
    orth = pl.concat(parts)
    coefs = np.array(coefs)
    t = coefs.mean(0) / coefs.std(0, ddof=1) * np.sqrt(len(coefs))
    print(f"\n2. Regressing {a.signal} z on the fund signals each month-end:")
    print(f"   average R^2 = {np.nanmean(r2s):.3f}  (share of our signal explained by the fund's signals)")
    with pl.Config(float_precision=3, tbl_width_chars=200):
        print(pl.DataFrame({"fund_signal": names, "avg_coef": coefs.mean(0), "t_stat": t}))

    orth = orth.with_columns(zs("resid").clip(-Z_CLIP, Z_CLIP).alias("z_orth"))
    keep = orth.group_by("date").agg(pl.corr("z_orth", y).alias("c"))["c"].mean()
    print(f"   correlation of orthogonalized z with the original: {keep:.3f}")

    tag = "" if not a.against else "_" + "_".join(sorted(a.against))
    out = HERE / "data" / f"alphas_{a.signal}_specific_orth{tag}.parquet"
    (orth.with_columns((IC * pl.col("z_orth") * pl.col("specific_risk")).alias("alpha"))
         .filter(pl.col("alpha").is_finite())
         .select("date", "barrid", "alpha", "predicted_beta", "benchmark_weight")
         .sort("date", "barrid")
         .write_parquet(out))
    print(f"\nwrote {out.name}; backtest it with:  python submit_alpha.py data/{out.name}")


if __name__ == "__main__":
    main()
