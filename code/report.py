"""Ex post evaluation of backtests over a chosen period, any rebalance frequency.

    python report.py --runs "_train_" --start 2000-01-01 --end 2019-12-31 --tag train

For every run in weights/<name>/<risk>/ whose name matches --runs (regex): weights set on
rebalance date t are held until the next rebalance; weights on day d earn day d+1's return.
Reports, within [start, end]:
    active_return_ann   mean daily active return x 252
    tracking_error      ex post: std of daily active return x sqrt(252)
    IR, IR_t            active_return_ann / tracking_error, and its t-stat
    max_drawdown        largest peak-to-trough fall in cumulative active log return
    turnover_ann        one-way: sum over rebalances of 0.5 * sum|w_t - w_prev|, per year
    avg_gross           average sum of |active weights| at rebalances
Writes results/report_<tag>.csv, results/daily_<tag>.parquet, results/cum_active_<tag>.png.
Run as a SLURM job (daily runs are large):
    sbatch -N1 -c4 --mem=64G -t 01:00:00 -o logs/report_%j.out \\
      --wrap "source ../sf-quant/.venv/bin/activate && python report.py --runs _train_ --tag train"
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ANN = 252


def load_runs(pattern: str) -> dict[str, pl.DataFrame]:
    runs = {}
    for d in sorted((HERE / "weights").glob("*/*")):
        name = d.parent.name
        files = sorted(d.glob("*.parquet"))
        if files and re.search(pattern, name):
            runs[name] = pl.read_parquet(files).select("date", "barrid", "weight")
    if not runs:
        raise FileNotFoundError(f"no weights matching {pattern!r}")
    return runs


def hold(w: pl.DataFrame, days: pl.Series) -> pl.DataFrame:
    """Expand rebalance weights to every trading day until the next rebalance (exclusive)."""
    rebal = w.select("date").unique().sort("date")["date"]
    cal = pl.DataFrame({"date": days}).filter(pl.col("date") >= rebal.min()).unique().sort("date")
    cal = cal.join_asof(pl.DataFrame({"rebal": rebal}).sort("rebal"), left_on="date", right_on="rebal")
    return cal.join(w.rename({"date": "rebal"}), on="rebal").drop("rebal")


def turnover(w: pl.DataFrame) -> pl.DataFrame:
    """One-way turnover at each rebalance: 0.5 * sum |w_t - w_prev| (entries and exits included)."""
    idx = w.select("date").unique().sort("date").with_row_index("k")
    w = w.join(idx, on="date")
    prev = w.select((pl.col("k") + 1).alias("k"), "barrid", pl.col("weight").alias("w_prev"))
    j = w.join(prev, on=["k", "barrid"], how="full", coalesce=True).filter(pl.col("k") > 0)
    j = j.with_columns(pl.col("weight").fill_null(0.0), pl.col("w_prev").fill_null(0.0))
    return (j.group_by("k").agg((0.5 * (pl.col("weight") - pl.col("w_prev")).abs().sum()).alias("turn"))
              .join(idx, on="k").select("date", "turn").sort("date"))


def metrics(active: np.ndarray, turns: pl.DataFrame, gross: float, years: float) -> dict:
    s = active.std(ddof=1)
    cum = np.cumsum(np.log1p(active))
    dd = (cum - np.maximum.accumulate(np.maximum(cum, 0))).min()
    return {"active_return_ann": active.mean() * ANN, "tracking_error": s * np.sqrt(ANN),
            "IR": active.mean() / s * np.sqrt(ANN), "IR_t": active.mean() / s * np.sqrt(len(active)),
            "max_drawdown": dd, "turnover_ann": turns["turn"].sum() / years,
            "rebalances_per_year": turns.height / years, "avg_gross": gross}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="_train_", help="regex on run names, e.g. _train_ or _test_")
    p.add_argument("--start", default="2000-01-01")
    p.add_argument("--end", default="2019-12-31")
    p.add_argument("--tag", default="train")
    a = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    import sf_quant.data as sfd

    OUT.mkdir(exist_ok=True)
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    runs = load_runs(a.runs)
    assets = (sfd.load_assets(start=start, end=end + dt.timedelta(days=10), in_universe=True,
                              columns=["date", "barrid", "return"])
                .sort("barrid", "date")
                .with_columns((pl.col("return") / 100).shift(-1).over("barrid").alias("fwd")))
    days = assets.select("date").unique()["date"]
    bench = (sfd.load_benchmark(start=start, end=end + dt.timedelta(days=10))
               .join(assets.select("date", "barrid", "fwd"), on=["date", "barrid"], how="left")
               .group_by("date").agg((pl.col("weight") * pl.col("fwd")).sum().alias("bench")))

    rows, daily = [], []
    for name, w in runs.items():
        w = w.filter(pl.col("date").is_between(start, end))
        r = (hold(w, days).join(assets.select("date", "barrid", "fwd"), on=["date", "barrid"], how="left")
               .group_by("date").agg((pl.col("weight") * pl.col("fwd").fill_null(0.0)).sum().alias("active"))
               .join(bench, on="date", how="inner")
               .filter(pl.col("date").is_between(start, end), pl.col("date") < days.max())
               .sort("date"))
        years = (r["date"].max() - r["date"].min()).days / 365.25
        gross = w.group_by("date").agg(pl.col("weight").abs().sum())["weight"].mean()
        m = metrics(r["active"].to_numpy(), turnover(w), gross, years)
        rows.append({"run": name, "start": r["date"].min(), "end": r["date"].max(), **m,
                     "bench_return_ann": r["bench"].mean() * ANN})
        daily.append(r.with_columns(pl.lit(name).alias("run")))
        print(f"done {name}")

    rep = pl.DataFrame(rows).sort("run")
    rep.write_csv(OUT / f"report_{a.tag}.csv")
    d = pl.concat(daily)
    d.write_parquet(OUT / f"daily_{a.tag}.parquet")
    with pl.Config(tbl_cols=-1, tbl_width_chars=240, float_precision=3, fmt_str_lengths=50, tbl_rows=50):
        print(rep.drop("start", "end"))

    fig, ax = plt.subplots(figsize=(12, 5))
    for name in rep["run"]:
        x = d.filter(pl.col("run") == name)
        ax.plot(x["date"], np.cumsum(np.log1p(x["active"].to_numpy())) * 100, lw=1.5, label=name)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title(f"Cumulative active log return ({a.start} to {a.end})", loc="left", fontweight="bold")
    ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / f"cum_active_{a.tag}.png", dpi=200)
    print(f"\nWrote results/report_{a.tag}.csv and results/cum_active_{a.tag}.png")


if __name__ == "__main__":
    main()
