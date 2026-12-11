#!/bin/bash
#SBATCH --job-name=run4_preflight
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --time=00:20:00
#SBATCH --mem=32G
#SBATCH --output=logs/run4_preflight_%j.out
#SBATCH --error=logs/run4_preflight_%j.err
set -euo pipefail

SCRATCH="${SCRATCH:-$HOME/scratch}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export TOKENIZERS_PARALLELISM=false

module load anaconda3/2023.03 2>/dev/null || module load python/3.12.5 2>/dev/null || true
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true
if [ -d "$SCRATCH/vlm_placement_env" ]; then
    source activate "$SCRATCH/vlm_placement_env" 2>/dev/null || export PATH="$SCRATCH/vlm_placement_env/bin:$PATH"
elif [ -d "$SCRATCH/capstone_env" ]; then
    source "$SCRATCH/capstone_env/bin/activate"
fi

cd "$REPO_DIR"
TMP_RUNS="runs/_preflight_tmp"
rm -rf "$TMP_RUNS"
mkdir -p "$TMP_RUNS"

echo "[1/4] Mini Stage A (DexYCB 2 seqs, S0_oracle & S5_gdino_sam2)..."
python scripts/run_stage_a_dexycb.py --run_id pf_a_oracle --method S0_oracle --dex_root "$SCRATCH/capstone_datasets/dexycb" --split_path "$TMP_RUNS/dex_split.json" --output_dir "$TMP_RUNS/pf_a_oracle" --max_sequences 2 --max_frames_per_seq 12 --frame_stride 6
python scripts/run_stage_a_dexycb.py --run_id pf_a_gsam --method S5_gdino_sam2 --dex_root "$SCRATCH/capstone_datasets/dexycb" --split_path "$TMP_RUNS/dex_split.json" --output_dir "$TMP_RUNS/pf_a_gsam" --max_sequences 2 --max_frames_per_seq 12 --frame_stride 6

echo "[2/4] Mini Stage B0 Sim Cache (2 succ + 2 fail eps)..."
python scripts/prepare_stage_b_cache.py --slot pf_test --method S1_hsv --cross_view 0 --max_succ_eps 2 --max_fail_eps 2 --dex_train_seqs 2 --cache_dir "$TMP_RUNS/cache" --split_path "$TMP_RUNS/sim_split.json" --rft_root "$SCRATCH/capstone_datasets/RFT-reference-trajectory" --dex_root "$SCRATCH/capstone_datasets/dexycb"

echo "[3/4] Mini Stage B1 (5.0s World Model 2 epochs)..."
python scripts/run_stage_b_wm.py --run_id pf_b1_5s --output_dir "$TMP_RUNS/pf_b1_5s" --cache_dir "$TMP_RUNS/cache" --perception_slot pf_test --horizon_sec 5.0 --epochs 2 --max_train_samples 16

echo "[4/4] Mini Stage B2 (397K Student + InternVL3-2B VRAM check)..."
python scripts/run_stage_b_critic.py --run_id pf_b2_stu --output_dir "$TMP_RUNS/pf_b2_stu" --cache_dir "$TMP_RUNS/cache" --perception_slot pf_test --critic_variant student_multimodal_sage --epochs 2
python scripts/run_stage_b_critic.py --run_id pf_b2_vlm --output_dir "$TMP_RUNS/pf_b2_vlm" --cache_dir "$TMP_RUNS/cache" --perception_slot pf_test --critic_variant internvl3_2b_lora_pddl --vlm_train_samples 2 --vlm_eval_windows 2

echo "[PREFLIGHT PASS] GPU pipeline verified without OOM or missing packages."
