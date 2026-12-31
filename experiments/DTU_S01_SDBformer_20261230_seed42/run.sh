#!/bin/bash
#SBATCH -p gpu3node
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --mem=14G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%A_%a.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 MPLBACKEND=Agg
exec python -Bu train.py "$@"
