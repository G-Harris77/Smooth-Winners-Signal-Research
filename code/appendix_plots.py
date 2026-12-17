"""Appendix plots, train period only (2000-2019): reversal research and NA-as-volatility.

Uses files already on the cluster from earlier runs:
    data/rev_signals_monthly.parquet, data/rev_signals_monthly_skip.parquet   (reversal.py)
    data/signals_monthly.parquet                                              (build_alphas.py)
    results/daily_returns.parquet                                             (results.py)
Writes results/appendix/A1_reversal_heatmap.png, A2_reversal_backtests.png,
A3_na_volatility.png, A4_na_cond_orth.png, and prints the train-period numbers behind them.

    sbatch -N1 -c4 --mem=32G -t 00:30:00 -o logs/appendix_%j.out \\
      --wrap "source ../sf-quant/.venv/bin/activate && python appendix_plots.py"
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from na_only import add_scores

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "appendix"
TRAIN_END = dt.date(2019, 12, 31)
LAST_FORMATION = dt.date(2019, 11, 30)      # its next month (Dec 2019) is the last train month


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def grid_5x5(path: Path) -> np.ndarray:
    s = pl.read_parquet(path).filter(pl.col("date") <= LAST_FORMATION).drop_nulls("next_ret")
    cell = (s.group_by("date", "ret_q", "na_q").agg(pl.col("next_ret").mean())
              .group_by("ret_q", "na_q").agg((pl.col("next_ret").mean() * 100).alias("r")))
    g = np.full((5, 5), np.nan)
    for r in cell.iter_rows(named=True):
        g[r["ret_q"] - 1, r["na_q"] - 1] = r["r"]
    return g


def a1_heatmap() -> None:
    panels = [("Formed through month-end", HERE / "data" / "rev_signals_monthly.parquet"),
              ("Skip a day (formed through the day before)", HERE / "data" / "rev_signals_monthly_skip.parquet")]
    grids = [(t, grid_5x5(p)) for t, p in panels if p.exists()]
    lo = min(np.nanmin(g) for _, g in grids); hi = max(np.nanmax(g) for _, g in grids)
    fig, axes = plt.subplots(1, len(grids), figsize=(6.6 * len(grids), 5), squeeze=False)
    fig.subplots_adjust(wspace=0.3)
    for ax, (title, g) in zip(axes[0], grids):
        im = ax.imshow(g, cmap="Blues", vmin=lo, vmax=hi)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center",
                        color="white" if g[i, j] > (lo + hi) / 2 else "black", fontsize=11)
        ax.set_xticks(range(5), ["1\nsmoothest", "2", "3", "4", "5\njumpiest"])
        ax.set_yticks(range(5), ["1 losers", "2", "3", "4", "5 winners"])
        ax.set_xlabel("Smoothness quintile (within return quintile)")
        if ax is axes[0][0]:
            ax.set_ylabel("Last month's return quintile")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        print(f"A1 {title}: losers smoothest {g[0, 0]:.2f}% vs jumpiest {g[0, 4]:.2f}% "
              f"(gap {g[0, 0] - g[0, 4]:.2f}%/month)")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Mean next-month return, %")
    fig.suptitle("Next-month return by last month's return and path smoothness (train, 2000-2019)",
                 x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / "A1_reversal_heatmap.png", dpi=200, bbox_inches="tight")


def daily_runs(names: dict[str, str]) -> pl.DataFrame:
    d = (pl.read_parquet(HERE / "results" / "daily_returns.parquet")
           .filter(pl.col("run").is_in(list(names)), pl.col("date") <= TRAIN_END))
    missing = set(names) - set(d["run"].unique().to_list())
    if missing:
        print("  not found in daily_returns.parquet:", sorted(missing))
    return d


def cum_plot(names: dict[str, str], title: str, fname: str, tag: str) -> None:
    d = daily_runs(names)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for run, label in names.items():
        x = d.filter(pl.col("run") == run).sort("date")
        if x.is_empty():
            continue
        a = x["active"].to_numpy()
        ir = a.mean() / a.std(ddof=1) * np.sqrt(252); t = a.mean() / a.std(ddof=1) * np.sqrt(len(a))
        print(f"{tag} {label:34s} {a.mean() * 252:+.2%}/yr  IR {ir:+.2f}  t {t:+.2f}")
        ax.plot(x["date"], np.cumsum(np.log1p(a)) * 100, lw=1.6, label=f"{label} (IR {ir:.2f})")
    ax.axhline(0, color="gray", lw=0.8)
    style(ax, title, "%")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=200)


def a3_volatility() -> None:
    s = add_scores(pl.read_parquet(HERE / "data" / "signals_monthly.parquet").filter(pl.col("date") <= TRAIN_END))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for score, label in [("na_cond", "Smoothness, move size held fixed (na_cond)"),
                         ("na_only", "Smoothness, raw (na_only)")]:
        dec = (s.with_columns(((pl.col(score).rank().over("date") - 1) / pl.len().over("date") * 10)
                              .floor().clip(0, 9).cast(pl.Int8).add(1).alias("dec"))
                 .group_by("dec").agg((pl.col("specific_risk").mean() * 100).alias("risk"),
                                      pl.col("predicted_beta").mean().alias("beta"))
                 .sort("dec"))
        axes[0].plot(dec["dec"], dec["risk"], marker="o", lw=1.8, label=label)
        axes[1].plot(dec["dec"], dec["beta"], marker="o", lw=1.8, label=label)
        rho = s.group_by("date").agg(pl.corr(score, "specific_risk", method="spearman").alias("c"))["c"].mean()
        print(f"A3 {score}: specific risk decile 1 {dec['risk'][0]:.1f}% -> decile 10 {dec['risk'][-1]:.1f}%; "
              f"avg monthly rank corr with specific risk {rho:+.2f}")
    for ax, title, yl in [(axes[0], "Average specific risk by score decile", "Annual specific risk, %"),
                          (axes[1], "Average predicted beta by score decile", "Beta")]:
        style(ax, title, yl)
        ax.set_xlabel("Score decile (10 = smoothest = highest score)")
        ax.set_xticks(range(1, 11))
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Pure smoothness is mostly a low-risk tilt (train, 2000-2019)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "A3_na_volatility.png", dpi=200)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a1_heatmap()
    cum_plot({"rev1_specific_fund @ 0.05": "Plain 1-month reversal",
              "smooth_rev_specific_fund @ 0.05": "Reversal in smooth stocks",
              "jumpy_rev_specific_fund @ 0.05": "Reversal in jumpy stocks"},
             "1-month reversal split by smoothness: cumulative active return (long-only, train)",
             "A2_reversal_backtests.png", "A2")
    a3_volatility()
    cum_plot({"na_cond_specific_fund @ 0.05": "Smoothness alone (na_cond)",
              "na_cond_specific_orth_ivol_fund @ 0.05": "na_cond, fund ivol removed",
              "na_cond_specific_orth_fund @ 0.05": "na_cond, all six fund signals removed"},
             "Pure smoothness after removing the fund's risk signals: cumulative active return (train)",
             "A4_na_cond_orth.png", "A4")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
