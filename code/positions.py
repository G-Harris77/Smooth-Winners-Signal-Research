"""Major positions and Barra exposures of test-set backtests.

    python positions.py --runs sw_orth_monthly_test_fund sw_orth_monthly_test_longshort

For each run (weights/<run>/0.05/), over the test period:
  Positions: average active weight per stock across rebalances (absent = 0), share of rebalances
             it was overweight; top 15 overweights and top 10 underweights.
  Exposures: active exposure to each Barra factor at every rebalance, sum_i h_i * X_ik, averaged
             over time; style factors shown in full, industries the 8 largest by |average|.
Writes results/positions_<run>.csv, results/exposures_test.csv, results/exposures_test.png.
    sbatch -N1 -c4 --mem=48G -t 00:45:00 -o logs/positions_%j.out \\
      --wrap "source ../sf-quant/.venv/bin/activate && python positions.py --runs ..."
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
STYLES = ["BETA", "SIZE", "MIDCAP", "MOMENTUM", "RESVOL", "LTREVRSL", "VALUE", "EARNYILD", "GROWTH",
          "LEVERAGE", "LIQUIDTY", "DIVYILD", "PROFIT", "EARNQLTY", "MGMTQLTY", "PROSPECT"]
PREFIX = "USSLOWL_"


def column_names(x) -> list[str]:
    """get_*_columns() may return a list, a dict, or a (column, dtype) table."""
    cols = getattr(x, "columns", None)
    if cols is not None and "column" in list(cols):
        return [str(v) for v in x["column"].to_list()]
    if isinstance(x, dict):
        return [str(k) for k in x]
    return [str(v) for v in x]


def exposure_factor_names(sfd) -> list[str]:
    names = [c for c in column_names(sfd.get_exposures_columns()) if c.startswith(PREFIX)]
    if names:
        return names
    import os                                                     # fallback: read the files' own schema
    root = os.path.expanduser(os.path.expandvars(os.environ.get("ROOT", "~")))
    files = sorted((Path(root) / "groups/grp_quant/database" / os.environ.get("DATABASE", "production") / "exposures")
                   .glob("exposures_*.parquet"))
    return [c for c in pl.scan_parquet(files[-1]).collect_schema().names() if c.startswith(PREFIX)] if files else []


def top_positions(w: pl.DataFrame) -> pl.DataFrame:
    n = w["date"].n_unique()
    return (w.group_by("barrid").agg((pl.col("weight").sum() / n).alias("avg_active_weight"),
                                     ((pl.col("weight") > 1e-6).sum() / n).alias("share_overweight"))
              .sort("avg_active_weight", descending=True))


def exposures(w: pl.DataFrame, X: pl.DataFrame, factors: list[str]) -> pl.DataFrame:
    """Each rebalance uses the stock's most recent exposures on or before that date (within 10 days)."""
    X = X.rename({"date": "xdate"}).sort("xdate")
    j = w.sort("date").join_asof(X, left_on="date", right_on="xdate", by="barrid",
                                 strategy="backward", tolerance=dt.timedelta(days=10))
    j = j.drop_nulls(factors[0])
    return j.group_by("date").agg([(pl.col("weight") * pl.col(f)).sum().alias(f) for f in factors]).sort("date")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2025-12-31")
    a = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
    import sf_quant.data as sfd

    OUT.mkdir(exist_ok=True)
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    runs = {r: pl.read_parquet(sorted((HERE / "weights" / r / "0.05").glob("*.parquet")))
                 .select("date", "barrid", "weight").filter(pl.col("date").is_between(start, end)) for r in a.runs}
    dates = sorted({d for w in runs.values() for d in w["date"].unique().to_list()})

    allcols = exposure_factor_names(sfd)
    if not allcols:
        raise RuntimeError(f"no exposure columns found; get_exposures_columns() returned {type(sfd.get_exposures_columns())}")
    X = sfd.load_exposures(start=min(dates) - dt.timedelta(days=15), end=max(dates), in_universe=True,
                           columns=["date", "barrid"] + allcols)
    print(f"exposures loaded: {X.height:,} rows, {X['date'].n_unique()} dates, {X['date'].min()} to {X['date'].max()}, "
          f"{len(allcols)} factors; barrid example {X['barrid'][0] if X.height else None}")
    acols = column_names(sfd.get_assets_columns())
    print("asset columns that could hold names:", [c for c in acols if any(k in c.lower() for k in ("tick", "name", "sym", "cusip", "permno"))])
    names = None
    for c in ["ticker", "Ticker", "symbol", "name", "company_name"]:
        if c in acols:
            names = (sfd.load_assets(start=min(dates), end=max(dates), in_universe=True, columns=["date", "barrid", c])
                       .sort("date").group_by("barrid").agg(pl.col(c).last().alias("name")))
            break

    rows = []
    for r, w in runs.items():
        tp = top_positions(w)
        if names is not None:
            tp = tp.join(names, on="barrid", how="left")
        tp.write_csv(OUT / f"positions_{r}.csv")
        with pl.Config(tbl_rows=20, float_precision=4, tbl_width_chars=160):
            print(f"\n{r}: top 15 overweights (average active weight over {w['date'].n_unique()} rebalances)")
            print(tp.head(15))
            print(f"{r}: top 10 underweights")
            print(tp.tail(10).sort("avg_active_weight"))
        e = exposures(w, X, allcols)
        print(f"{r}: exposures matched on {e.height} of {w['date'].n_unique()} rebalance dates")
        if e.is_empty():
            continue
        avg = e.select([pl.col(c).mean() for c in allcols]).row(0, named=True)
        for c, v in avg.items():
            f = c.removeprefix(PREFIX)
            rows.append({"run": r, "factor": f, "kind": "style" if f in STYLES else "industry", "avg_exposure": v})

    ex = pl.DataFrame(rows)
    ex.write_csv(OUT / "exposures_test.csv")
    styles = ex.filter(pl.col("kind") == "style").pivot(on="run", index="factor", values="avg_exposure")
    inds = ex.filter(pl.col("kind") == "industry")
    top_ind = (inds.group_by("factor").agg(pl.col("avg_exposure").abs().max().alias("m"))
                  .sort("m", descending=True).head(8)["factor"].to_list())
    with pl.Config(tbl_rows=30, float_precision=3, tbl_width_chars=160):
        print("\nAverage active style exposures (Barra, in factor standard deviations):")
        print(styles.sort("factor"))
        print("Largest average active industry exposures (share of portfolio):")
        print(inds.filter(pl.col("factor").is_in(top_ind)).pivot(on="run", index="factor", values="avg_exposure"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [3, 2]})
    for ax, kind, keep in [(axes[0], "style", STYLES), (axes[1], "industry", top_ind)]:
        sub = ex.filter(pl.col("kind") == kind, pl.col("factor").is_in(keep))
        order = [f for f in keep if f in sub["factor"].to_list()]
        y = np.arange(len(order)); hgt = 0.8 / len(runs)
        for i, r in enumerate(runs):
            v = {d["factor"]: d["avg_exposure"] for d in sub.filter(pl.col("run") == r).to_dicts()}
            ax.barh(y + i * hgt, [v.get(f, 0) for f in order], height=hgt, label=r)
        ax.set_yticks(y + hgt * (len(runs) - 1) / 2, order); ax.invert_yaxis()
        ax.axvline(0, color="gray", lw=0.8); ax.grid(alpha=0.3, axis="x")
        ax.set_title("Style factors (std devs)" if kind == "style" else "Largest industries (weight)", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Average active Barra exposures ({a.start} to {a.end})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "exposures_test.png", dpi=200)
    print("\nWrote results/exposures_test.png, results/exposures_test.csv, results/positions_<run>.csv")


if __name__ == "__main__":
    main()
