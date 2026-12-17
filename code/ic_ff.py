"""Train-set predictive tests: cumulative IC and Fama-French 5 + momentum regressions.

    python ic_ff.py                      (train: holding months 2000-07 to 2019-12)
    python ic_ff.py --active results/daily_train.parquet   (also regress backtest active returns)

1. Monthly rank IC: Spearman correlation, across stocks, between each month-end score and the
   stock's return over the FOLLOWING calendar month. Scores: smooth winners (A), A
   orthogonalized to the fund's signals (if given), and plain 6-month momentum. Cumulative
   IC plot: results/ic_cumulative_train.png
2. Portfolio returns, equal-weighted, rebalanced monthly from the same month-end signals:
       SW   smooth winners                 (the competition long-only strategy)
       W    all winners: top 20% by 6-month return in the whole universe
       U    the whole eligible universe
   Regressed on Mkt-RF, SMB, HML, RMW, CMA, Mom (Ken French data, Newey-West t, 6 lags):
       SW - RF   does the strategy earn alpha after the factors?
       SW - W    does smoothness add to momentum?  (both legs are winners)
       SW - U    does it beat its own universe?
3. Optional: each backtest's monthly active return on the same factors.
Months after 2019-12 are never read.

Needs data/fama_french/F-F_Research_Data_5_Factors_2x3_CSV.zip and F-F_Momentum_Factor_CSV.zip.
Run as a SLURM job (loads daily returns):
    sbatch -N1 -c4 --mem=48G -t 00:45:00 -o logs/ic_ff_%j.out \\
      --wrap "source ../sf-quant/.venv/bin/activate && python ic_ff.py --orth <orth alpha file>"
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import re
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from signals import IC

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
LAST_MONTH = dt.date(2019, 12, 1)          # last holding month in the train set
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]


def read_ff(path: Path) -> pl.DataFrame:
    """Monthly section of a Ken French CSV zip -> month (date), columns in decimals."""
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    header, rows = None, []
    for line in text.splitlines():
        if "Annual" in line:
            break
        cells = [c.strip() for c in line.split(",")]
        if header is None and len(cells) > 1 and cells[0] == "" and any(c for c in cells[1:]):
            header = cells[1:]
        elif header and re.fullmatch(r"\d{6}", cells[0]):
            rows.append([cells[0]] + [float(c) / 100 for c in cells[1:len(header) + 1]])
    df = pl.DataFrame(rows, schema=["ym"] + header, orient="row")
    return df.with_columns(pl.col("ym").str.strptime(pl.Date, "%Y%m").alias("month")).drop("ym")


def load_factors(ff_dir: Path) -> pl.DataFrame:
    five = read_ff(ff_dir / "F-F_Research_Data_5_Factors_2x3_CSV.zip")
    mom = read_ff(ff_dir / "F-F_Momentum_Factor_CSV.zip").rename(lambda c: "Mom" if c.strip().lower() == "mom" else c)
    return five.join(mom.select("month", "Mom"), on="month", how="inner")


def ols_nw(y: np.ndarray, X: np.ndarray, lags: int = 6):
    """OLS with Newey-West standard errors. Returns coefficients, t-stats, R^2."""
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for L in range(1, lags + 1):
        G = Xe[L:].T @ Xe[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(Q @ S @ Q))
    return b, b / se, 1 - e.var() / y.var()


def monthly_returns(daily: pl.DataFrame) -> pl.DataFrame:
    return (daily.group_by("barrid", pl.col("date").dt.truncate("1mo").alias("month"))
                 .agg(((pl.col("return") + 1).product() - 1).alias("ret")))


def panel(sig: pl.DataFrame, mret: pl.DataFrame, orth: pl.DataFrame | None) -> pl.DataFrame:
    """Month-end scores joined to the stock's return over the next calendar month."""
    p = sig.with_columns(pl.col("date").dt.truncate("1mo").dt.offset_by("1mo").alias("month"))
    p = p.join(mret, on=["barrid", "month"], how="inner").filter(pl.col("month") <= LAST_MONTH)
    pct = (pl.col("pret").rank("average").over("date") - 1) / (pl.len().over("date") - 1)
    p = p.with_columns((pct >= 0.8).cast(pl.Float64).alias("winner"))
    if orth is not None:
        p = p.join(orth, on=["date", "barrid"], how="left")
    return p


def ic_series(p: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return (p.group_by("month").agg([pl.corr(c, "ret", method="spearman").alias(c) for c in cols])
              .sort("month").fill_nan(None))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--orth", default=None, help="orthogonalized month-end alpha file (optional)")
    a.add_argument("--active", default=None, help="results/daily_<tag>.parquet from report.py (optional)")
    a.add_argument("--ff-dir", default=str(HERE / "data" / "fama_french"))
    args = a.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    from build_alphas import load_daily

    OUT.mkdir(exist_ok=True)
    ff = load_factors(Path(args.ff_dir)).filter(pl.col("month") <= LAST_MONTH)
    sig = pl.read_parquet(HERE / "data" / "signals_monthly.parquet").filter(pl.col("date") < LAST_MONTH)
    orth = None
    if args.orth:
        orth = (pl.read_parquet(args.orth).join(sig.select("date", "barrid", "specific_risk"), on=["date", "barrid"])
                  .select("date", "barrid", (pl.col("alpha") / (IC * pl.col("specific_risk"))).alias("sw_orth")))
    daily, _ = load_daily(dt.date(2000, 1, 1), dt.date(2019, 12, 31))
    p = panel(sig, monthly_returns(daily), orth)

    # 1. ICs
    cols = ["smooth_winner"] + (["sw_orth"] if orth is not None else []) + ["mom6"]
    ics = ic_series(p, cols)
    print(f"Monthly rank IC, holding months {ics['month'].min()} to {ics['month'].max()} ({ics.height} months)")
    for c in cols:
        x = ics[c].drop_nulls().to_numpy()
        print(f"  {c:14s} mean {x.mean():+.4f}  t {x.mean() / x.std(ddof=1) * np.sqrt(len(x)):+.2f}  "
              f"positive {np.mean(x > 0):.0%} of months")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    labels = {"smooth_winner": "Smooth winners", "sw_orth": "Smooth winners, orthogonalized", "mom6": "6-month momentum"}
    for c in cols:
        ax.plot(ics["month"], ics[c].fill_null(0).cum_sum(), lw=1.8, label=labels[c])
    ax.axhline(0, color="gray", lw=0.8); ax.grid(alpha=0.3); ax.legend(frameon=False, loc="upper left")
    ax.set_title("Cumulative monthly rank IC (train, 2000-2019)", loc="left", fontweight="bold")
    ax.set_ylabel("Sum of monthly ICs")
    fig.tight_layout(); fig.savefig(OUT / "ic_cumulative_train.png", dpi=200)

    # 2. Equal-weighted portfolio returns and FF5 + Mom regressions
    port = (p.group_by("month").agg(
                pl.col("ret").filter(pl.col("smooth_winner") == 1).mean().alias("SW"),
                pl.col("ret").filter(pl.col("winner") == 1).mean().alias("W"),
                pl.col("ret").mean().alias("U"))
              .join(ff, on="month", how="inner").sort("month"))
    tests = {"SW - RF": port["SW"] - port["RF"], "SW - W": port["SW"] - port["W"], "SW - U": port["SW"] - port["U"]}

    # the comparable picture for a 1/0 signal: cumulative return of the spreads
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, label in [("SW - W", "Smooth winners minus all winners"), ("SW - U", "Smooth winners minus whole universe")]:
        y = tests[name].to_numpy()
        ax.plot(port["month"], np.cumsum(np.log1p(y)) * 100, lw=1.8,
                label=f"{label} ({y.mean() * 12:+.1%}/yr)")
    ax.axhline(0, color="gray", lw=0.8); ax.grid(alpha=0.3); ax.legend(frameon=False, loc="upper left")
    ax.set_title("Cumulative spread return, equal-weighted, monthly (train, 2000-2019)", loc="left", fontweight="bold")
    ax.set_ylabel("Cumulative log return, %")
    fig.tight_layout(); fig.savefig(OUT / "spread_cumulative_train.png", dpi=200)
    X = port.select(FACTORS).to_numpy()
    rows = []
    for name, y in tests.items():
        b, t, r2 = ols_nw(y.to_numpy(), X)
        rows.append({"test": name, "alpha_ann": b[0] * 12, "alpha_t": t[0], **{f: b[i + 1] for i, f in enumerate(FACTORS)},
                     "R2": r2, "months": len(y)})

    # 3. Optional: backtest active returns
    if args.active:
        act = (pl.read_parquet(args.active).filter(pl.col("date") <= dt.date(2019, 12, 31))
                 .group_by("run", pl.col("date").dt.truncate("1mo").alias("month")).agg(pl.col("active").sum())
                 .join(ff, on="month", how="inner").sort("run", "month"))
        for run in act["run"].unique().sort():
            x = act.filter(pl.col("run") == run)
            b, t, r2 = ols_nw(x["active"].to_numpy(), x.select(FACTORS).to_numpy())
            rows.append({"test": f"active: {run}", "alpha_ann": b[0] * 12, "alpha_t": t[0],
                         **{f: b[i + 1] for i, f in enumerate(FACTORS)}, "R2": r2, "months": x.height})
    res = pl.DataFrame(rows)
    tag = Path(args.active).stem.removeprefix("daily_") if args.active else "train"
    res.write_csv(OUT / f"ff_{tag}.csv")
    print("\nFF5 + Mom regressions (alpha annualized; Newey-West t, 6 lags):")
    with pl.Config(tbl_cols=-1, tbl_width_chars=240, float_precision=3, fmt_str_lengths=60, tbl_rows=40):
        print(res)
    print(f"\nWrote results/ic_cumulative_train.png, results/spread_cumulative_train.png and results/ff_{tag}.csv")


if __name__ == "__main__":
    main()
