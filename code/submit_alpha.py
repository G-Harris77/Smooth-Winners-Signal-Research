"""Submit a fund-mandate backtest (one SLURM task per year) for an existing alpha file.

    python submit_alpha.py data/alphas_smooth_winner_specific_orth.parquet --dry-run
    python submit_alpha.py data/alphas_smooth_winner_specific_orth.parquet

Run name = file name without 'alphas_' plus the constraint set, e.g.
smooth_winner_specific_orth_fund -> weights/smooth_winner_specific_orth_fund/<risk>/
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from sf_backtester import BacktestDynamicConfig, BacktestDynamicRunner, SlurmConfig

from submit import CONSTRAINT_SETS

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("alpha_file")
    p.add_argument("--constraints", default="fund", choices=list(CONSTRAINT_SETS))
    p.add_argument("--risk", type=float, default=0.05)
    p.add_argument("--project-root", default=os.environ.get("SF_PROJECT_ROOT", str(HERE.parent / "sf-quant")))
    p.add_argument("--time", default="01:00:00", help="SLURM time per year-task (daily rebalance needs more)")
    p.add_argument("--mem", default="16G")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    load_dotenv()
    email = os.environ.get("BYU_EMAIL")
    if not email:
        raise RuntimeError("export BYU_EMAIL=your_netid@byu.edu first")
    data = Path(a.alpha_file).resolve()
    if not data.exists():
        raise FileNotFoundError(data)

    name = f"{data.stem.removeprefix('alphas_')}_{a.constraints}"
    cfg = BacktestDynamicConfig(
        signal_name=name, data_path=str(data), target_active_risk=a.risk,
        active_weights=True, project_root=a.project_root, byu_email=email,
        constraints=CONSTRAINT_SETS[a.constraints],
        slurm=SlurmConfig(n_cpus=4, mem=a.mem, time=a.time, max_concurrent_jobs=30),
        output_dir=str(HERE / "weights" / name / str(a.risk)),
        logs_dir=str(HERE / "logs" / name / str(a.risk)),
    )
    print(f"\n>>> {name}")
    BacktestDynamicRunner(cfg).submit(dry_run=a.dry_run)


if __name__ == "__main__":
    main()
