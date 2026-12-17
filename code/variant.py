"""Build one alpha variant from data/signals_monthly.parquet and submit its backtest.

Reuses the signals already built by build_alphas.py (no data reload), so it runs in seconds.
    python variant.py --clip none --dry-run      # preview: smooth winners, no z clip
    python variant.py --clip none                # submit
    python variant.py --clip 5                   # looser clip
Weights: weights/<signal>_<sigma>_<noclip|clipX>_<constraints>/<risk>/<year>.parquet
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv
from sf_backtester import BacktestDynamicConfig, BacktestDynamicRunner, SlurmConfig

from signals import IC
from submit import CONSTRAINT_SETS, SIGNALS

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--signal", default="smooth_winner", choices=SIGNALS)
    p.add_argument("--sigma", default="specific", choices=["specific", "common"])
    p.add_argument("--clip", default="none", help="z-score clip, e.g. 3 or 5, or 'none'")
    p.add_argument("--constraints", default="fund", choices=list(CONSTRAINT_SETS))
    p.add_argument("--risk", type=float, default=0.05)
    p.add_argument("--project-root", default=os.environ.get("SF_PROJECT_ROOT", str(HERE.parent / "sf-quant")))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    load_dotenv()
    email = os.environ.get("BYU_EMAIL")
    if not email:
        raise RuntimeError("export BYU_EMAIL=your_netid@byu.edu first")

    sig = pl.read_parquet(HERE / "data" / "signals_monthly.parquet")
    z = ((pl.col(a.signal) - pl.col(a.signal).mean()) / pl.col(a.signal).std()).over("date")
    if a.clip != "none":
        c = float(a.clip)
        z = z.clip(-c, c)
    scale = pl.col("specific_risk") if a.sigma == "specific" else pl.lit(1.0)
    s = sig.with_columns(z.alias("z")).with_columns((IC * pl.col("z") * scale).alias("alpha"))

    per = s.group_by("date").agg(pl.col("z").max().alias("zmax"), pl.col("z").min().alias("zmin"))
    print(f"z per month-end: median max {per['zmax'].median():.2f} "
          f"(range {per['zmax'].min():.2f} to {per['zmax'].max():.2f}), median min {per['zmin'].median():.2f}")

    tag = "noclip" if a.clip == "none" else f"clip{a.clip}"
    data = HERE / "data" / f"alphas_{a.signal}_{a.sigma}_{tag}.parquet"
    (s.filter(pl.col("alpha").is_finite())
      .select("date", "barrid", "alpha", "predicted_beta", "benchmark_weight")
      .sort("date", "barrid")
      .write_parquet(data))
    print(f"wrote {data.name}")

    name = f"{a.signal}_{a.sigma}_{tag}_{a.constraints}"
    cfg = BacktestDynamicConfig(
        signal_name=name,
        data_path=str(data),
        target_active_risk=a.risk,
        active_weights=True,
        project_root=a.project_root,
        byu_email=email,
        constraints=CONSTRAINT_SETS[a.constraints],
        slurm=SlurmConfig(n_cpus=4, mem="16G", time="01:00:00", max_concurrent_jobs=30),
        output_dir=str(HERE / "weights" / name / str(a.risk)),
        logs_dir=str(HERE / "logs" / name / str(a.risk)),
    )
    print(f"\n>>> {name}")
    BacktestDynamicRunner(cfg).submit(dry_run=a.dry_run)


if __name__ == "__main__":
    main()
