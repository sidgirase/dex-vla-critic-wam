#!/bin/bash
#SBATCH --job-name=run4_b0_cache
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --time=01:15:00
#SBATCH --mem=32G
#SBATCH --output=logs/run4_b0_%A_%a.out
#SBATCH --error=logs/run4_b0_%A_%a.err
set -euo pipefail

SCRATCH="${SCRATCH:-$HOME/scratch}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

module load anaconda3/2023.03 2>/dev/null || module load python/3.12.5 2>/dev/null || true
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true
if [ -d "$SCRATCH/vlm_placement_env" ]; then
    source activate "$SCRATCH/vlm_placement_env" 2>/dev/null || export PATH="$SCRATCH/vlm_placement_env/bin:$PATH"
elif [ -d "$SCRATCH/capstone_env" ]; then
    source "$SCRATCH/capstone_env/bin/activate"
fi

cd "$REPO_DIR"
python scripts/manifest_tool_run4.py select-top2 --manifest_path runs/manifest_run4.json

SLOTS=("winner_1" "winner_2" "top1_dinov1_ref" "hsv_ref")
CV_FLAGS=(1 1 0 0)
IDX=$((SLURM_ARRAY_TASK_ID - 1))
SLOT="${SLOTS[$IDX]}"
CV="${CV_FLAGS[$IDX]}"

python scripts/prepare_stage_b_cache.py \
    --slot "$SLOT" \
    --winners_json runs/stage_a_winners.json \
    --cross_view "$CV" \
    --rft_root "$SCRATCH/capstone_datasets/RFT-reference-trajectory" \
    --dex_root "$SCRATCH/capstone_datasets/dexycb" \
    --cache_dir "$SCRATCH/capstone_datasets/run4_cache"
