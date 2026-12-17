# Smooth winners → fund optimizer (monthly)

Turns the competition strategy into Grinold–Kahn alphas for the Silver Fund's dynamic
backtester, rebalanced monthly.

## Pipeline (manual Ch. 4)
raw signal S → cross-sectional Z-score (clipped ±3) → alpha = IC · σ · Z → optimizer → active weights

| Signal | Raw S per stock, each month-end |
|---|---|
| `smooth_winner` (A) | 1 if in the smoothest 20% by normalized area AND top 20% of those by 6-month return, else 0 |
| `smooth_mom` (B) | 6-month momentum z-score inside the smoothest 20%, 0 elsewhere |
| `interaction` (C) | pct-rank(6-month return) × (1 − pct-rank(normalized area)) |
| `mom6` | 6-month log return (baseline) |

σ options: `specific` = each stock's Barra specific risk (fund's sf-quant convention);
`common` = one σ for all (manual eq. 4.4: alpha ∝ Z). IC = 0.05; scale doesn't change the portfolio.

Monthly: alpha files contain only the last trading day of each month, so the optimizer
solves ~12 portfolios/year; `results.py` holds each portfolio through the next month.

## Folder layout
```
shared-workspace/
├── sf-quant/        (.venv lives here)
├── sf-backtester/
└── botq_fund/       (this folder)
```

## Steps (on the supercomputer)
```bash
cd ~/shared-workspace/botq_fund
ln -s /apps/instructions_for_ai_agents/BYU_ORC_AGENTS.md BYU_ORC_AGENTS.md   # ORC policy for AI-assisted repos
source ../sf-quant/.venv/bin/activate
export BYU_EMAIL=your_netid@byu.edu          # ROOT and DATABASE: export, or put in .env here
mkdir -p logs

# 1. Build alphas as a SLURM job (heavy work stays off the login node)
sbatch --mail-user=$BYU_EMAIL run_build.sh
#    then read logs/build_<jobid>.out: stocks/month, smooth winners/month (~100),
#    benchmark weight covered, and the rank-IC table

# 2. Submit backtests
python submit.py --dry-run                               # preview
python submit.py                                         # A, B, C, mom6 · specific σ · fund mandate
python submit.py --sigma common                          # σ comparison
python submit.py --constraints unconstrained             # without LongOnly
squeue -u $USER                                          # check at most every minute or so

# 3. When jobs finish
python results.py        # results/summary.csv, yearly.csv, active_returns.png
```

Fund mandate = ZeroInvestment + LongOnly + ZeroBeta at 5% target active risk.
`results.py` reports active return, tracking error, IR, turnover, cost drag at 10 bps,
and checks (max |net|, max |beta|, min total weight ≥ 0).
