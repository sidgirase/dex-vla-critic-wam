#!/bin/bash
#SBATCH --job-name=run4_worker
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --time=01:30:00
#SBATCH --mem=32G
#SBATCH --output=logs/run4_worker_%A_%a.out
#SBATCH --error=logs/run4_worker_%A_%a.err
set -euo pipefail

SCRATCH="${SCRATCH:-$HOME/scratch}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TORCH_HOME="$SCRATCH/.cache/torch"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

module load anaconda3/2023.03 2>/dev/null || module load python/3.12.5 2>/dev/null || true
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true

if [ -d "$SCRATCH/vlm_placement_env" ]; then
    source activate "$SCRATCH/vlm_placement_env" 2>/dev/null || export PATH="$SCRATCH/vlm_placement_env/bin:$PATH"
elif [ -d "$SCRATCH/capstone_env" ]; then
    source "$SCRATCH/capstone_env/bin/activate"
fi

cd "$REPO_DIR"
python scripts/run4_dispatch_worker.py
