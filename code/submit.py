"""Submit monthly dynamic backtests to SLURM (one array task per year).

Because the alpha files contain month-end dates only, the optimizer solves ~12
portfolios a year; results.py holds each month-end portfolio through the next month.

    python submit.py --dry-run                     # preview
    python submit.py                               # A, B, C + momentum; specific-risk sigma; fund mandate
    python submit.py --sigma common                # same with alpha proportional to Z
    python submit.py --constraints unconstrained   # drop LongOnly (research comparison)

Weights: weights/<signal>_<sigma>_<constraints>/<risk>/<year>.parquet
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from sf_backtester import BacktestDynamicConfig, BacktestDynamicRunner, SlurmConfig

HERE = Path(__file__).resolve().parent
SIGNALS = ["smooth_winner", "smooth_mom", "interaction", "mom6"]
CONSTRAINT_SETS = {
    "fund": ["ZeroInvestment", "LongOnly", "ZeroBeta"],        # Silver Fund mandate
    "unconstrained": ["ZeroInvestment", "ZeroBeta"],           # long-short, no cap (levers up to ~5x: avoid)
    # long-short as a 130/30 fund: total portfolio (benchmark + active) gross exposure <= 1.6,
    # fully invested, so at most 130% long and 30% short
    "longshort": ["ZeroInvestment", "ZeroBeta", {"name": "GrossLeverage", "max_leverage": 1.6}],
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--signals", nargs="+", default=SIGNALS, choices=SIGNALS)
    p.add_argument("--sigma", nargs="+", default=["specific"], choices=["specific", "common"])
    p.add_argument("--constraints", nargs="+", default=["fund"], choices=list(CONSTRAINT_SETS))
    p.add_argument("--risk", type=float, default=0.05, help="target active risk (tracking error)")
    p.add_argument("--project-root", default=os.environ.get("SF_PROJECT_ROOT", str(HERE.parent / "sf-quant")),
                   help="folder whose .venv the SLURM jobs activate")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    load_dotenv()
    email = os.environ.get("BYU_EMAIL")
    if not email:
        raise RuntimeError("export BYU_EMAIL=your_netid@byu.edu first")
    if not (Path(a.project_root) / ".venv/bin/activate").exists():
        raise FileNotFoundError(f"no .venv in {a.project_root}; pass --project-root")

    for sig in a.signals:
        for sigma in a.sigma:
            data = HERE / "data" / f"alphas_{sig}_{sigma}.parquet"
            if not data.exists():
                raise FileNotFoundError(f"{data} missing; run build_alphas.py first")
            for cs in a.constraints:
                name = f"{sig}_{sigma}_{cs}"
                cfg = BacktestDynamicConfig(
                    signal_name=name,
                    data_path=str(data),
                    target_active_risk=a.risk,
                    active_weights=True,
                    project_root=a.project_root,
                    byu_email=email,
                    constraints=CONSTRAINT_SETS[cs],
                    # ~12 optimizations per year-task: modest resources and time (ORC: request what you need)
                    slurm=SlurmConfig(n_cpus=4, mem="16G", time="01:00:00", max_concurrent_jobs=30),
                    output_dir=str(HERE / "weights" / name / str(a.risk)),
                    logs_dir=str(HERE / "logs" / name / str(a.risk)),
                )
                print(f"\n>>> {name}")
                BacktestDynamicRunner(cfg).submit(dry_run=a.dry_run)


if __name__ == "__main__":
    main()
