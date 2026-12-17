#!/bin/bash
#SBATCH --job-name=botq_build_alphas
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/build_%j.out
#SBATCH --error=logs/build_%j.err
#SBATCH --mail-type=END,FAIL
# Submit from this folder:  mkdir -p logs && sbatch --mail-user=$BYU_EMAIL run_build.sh
# ROOT and DATABASE must be exported or set in .env in this folder.

source "${SF_PROJECT_ROOT:-../sf-quant}/.venv/bin/activate"
python build_alphas.py "$@"
