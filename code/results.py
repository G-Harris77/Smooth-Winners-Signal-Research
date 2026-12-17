"""Evaluate the monthly backtests once the SLURM jobs finish.

    python results.py

For every run in weights/<name>/<risk>/: hold each month-end portfolio (active weights h
on date t) through the following month. Weights on day d earn the return of day d+1, so the
month-end weights earn every daily return from t+1 through the next month-end. Weights are
held constant within the month (no drift).

Outputs in results/: summary.csv, yearly.csv, daily_returns.parquet, active_returns.png
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ANN = 252


def load_runs() -> dict[str, pl.DataFrame]:
    runs = {}
    for d in sorted((HERE / "weights").glob("*/*")):
        files = sorted(d.glob("*.parquet"))
        if files:
            runs[f"{d.parent.name} @ {d.name}"] = pl.read_parquet(files).select("date", "barrid", "weight")
    if not runs:
        raise FileNotFoundError("no weights yet; wait for the SLURM jobs")
    return runs


def hold_monthly(w: pl.DataFrame, days: pl.Series) -> pl.DataFrame:
    """Expand month-end weights to every trading day until the next rebalance (exclusive)."""
    rebal = w.select("date").unique().sort("date")["date"]
    cal = pl.DataFrame({"date": days}).filter(pl.col("date") >= rebal.min()).sort("date")
    cal = cal.join_asof(pl.DataFrame({"rebal": rebal}).sort("rebal"), left_on="date", right_on="rebal")
    return cal.join(w.rename({"date": "rebal"}), on="rebal").drop("rebal")


def main() -> None:
    load_dotenv()
    import sf_quant.data as sfd

    OUT.mkdir(exist_ok=True)
    runs = load_runs()
    start = min(w["date"].min() for w in runs.values())
    end = max(w["date"].max() for w in runs.values()) + dt.timedelta(days=40)

    assets = (sfd.load_assets(start=start, end=end, in_universe=True, columns=["date", "barrid", "return", "predicted_beta"])
                .sort("barrid", "date")
                .with_columns((pl.col("return") / 100).shift(-1).over("barrid").alias("fwd")))
    days = assets.select("date").unique()["date"]
    bench = (sfd.load_benchmark(start=start, end=end).join(assets.select("date", "barrid", "fwd"), on=["date", "barrid"], how="left")
               .group_by("date").agg((pl.col("weight") * pl.col("fwd")).sum().alias("bench")))
    bw = sfd.load_benchmark(start=start, end=end).select("date", "barrid", pl.col("weight").alias("b"))

    rows, daily_all, yearly = [], [], []
    for name, w in runs.items():
        held = hold_monthly(w, days)
        r = (held.join(assets.select("date", "barrid", "fwd"), on=["date", "barrid"], how="left")
                 .group_by("date").agg((pl.col("weight") * pl.col("fwd").fill_null(0.0)).sum().alias("active"))
                 .join(bench, on="date", how="inner").sort("date")
                 .filter(pl.col("date") < pl.col("date").max()))          # last day has no next-day return
        a = r["active"].to_numpy(); tot = a + r["bench"].to_numpy()
        cum = np.cumsum(np.log1p(a)); dd = (cum - np.maximum.accumulate(np.maximum(cum, 0))).min()

        # rebalance-level checks
        chk = (w.join(assets.select("date", "barrid", "predicted_beta"), on=["date", "barrid"], how="left")
                 .join(bw, on=["date", "barrid"], how="left").with_columns(pl.col("b").fill_null(0.0))
                 .group_by("date").agg(pl.col("weight").sum().alias("net"),
                                       (pl.col("weight") * pl.col("predicted_beta")).sum().alias("beta"),
                                       (pl.col("weight") + pl.col("b")).min().alias("min_total_w"),
                                       pl.col("weight").abs().sum().alias("gross"),
                                       (pl.col("weight") > 1e-6).sum().alias("n_over")).sort("date"))
        wide = w.pivot(on="date", index="barrid", values="weight", sort_columns=True).fill_null(0.0)
        turn = np.abs(np.diff(wide.drop("barrid").to_numpy(), axis=1)).sum(axis=0) / 2

        rows.append({
            "run": name, "months": chk.height,
            "active_return_ann": a.mean() * ANN, "tracking_error": a.std(ddof=1) * np.sqrt(ANN),
            "IR": a.mean() / a.std(ddof=1) * np.sqrt(ANN),
            "IR_t": a.mean() / a.std(ddof=1) * np.sqrt(len(a)),
            "active_max_log_dd": dd,
            "total_return_ann": tot.mean() * ANN, "bench_return_ann": r["bench"].mean() * ANN,
            "one_way_turnover_per_month": turn.mean(),
            "cost_drag_10bps_ann": turn.mean() * 12 * 0.001,
            "avg_gross_active": chk["gross"].mean(), "avg_overweights": chk["n_over"].mean(),
            "max_abs_net": chk["net"].abs().max(), "max_abs_beta": chk["beta"].abs().max(),
            "min_total_weight": chk["min_total_w"].min(),
        })
        daily_all.append(r.with_columns(pl.lit(name).alias("run")))
        yearly.append(r.group_by(pl.col("date").dt.year().alias("year"))
                       .agg((pl.col("active").sum()).alias("active_return"),
                            (pl.col("active").std() * np.sqrt(ANN)).alias("tracking_error"))
                       .with_columns(pl.lit(name).alias("run")))

    summary = pl.DataFrame(rows).sort("IR", descending=True)
    summary.write_csv(OUT / "summary.csv")
    pl.concat(yearly).sort("run", "year").write_csv(OUT / "yearly.csv")
    d = pl.concat(daily_all); d.write_parquet(OUT / "daily_returns.parquet")
    with pl.Config(tbl_cols=-1, tbl_width_chars=220, float_precision=3, fmt_str_lengths=60):
        print(summary)

    fig, ax = plt.subplots(figsize=(11, 5))
    for name in summary["run"]:
        x = d.filter(pl.col("run") == name)
        ax.plot(x["date"], np.cumsum(np.log1p(x["active"].to_numpy())) * 100, lw=1.5, label=name)
    ax.axhline(0, color="#888", lw=1)
    ax.set_title("Cumulative active log return (monthly rebalance)", loc="left", fontweight="bold")
    ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "active_returns.png", dpi=200)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
