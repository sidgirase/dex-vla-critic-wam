#!/bin/bash
#SBATCH --job-name=run4_agg
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --time=00:15:00
#SBATCH --mem=8G
#SBATCH --output=logs/run4_agg_%j.out
#SBATCH --error=logs/run4_agg_%j.err
set -euo pipefail

SCRATCH="${SCRATCH:-$HOME/scratch}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"

module load anaconda3/2023.03 2>/dev/null || module load python/3.12.5 2>/dev/null || true
if [ -d "$SCRATCH/vlm_placement_env" ]; then
    source activate "$SCRATCH/vlm_placement_env" 2>/dev/null || export PATH="$SCRATCH/vlm_placement_env/bin:$PATH"
elif [ -d "$SCRATCH/capstone_env" ]; then
    source "$SCRATCH/capstone_env/bin/activate"
fi

cd "$REPO_DIR"
python scripts/aggregate_run4.py --runs_root runs
python scripts/manifest_tool_run4.py status --manifest_path runs/manifest_run4.json

