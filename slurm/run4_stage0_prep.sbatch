#!/bin/bash
#SBATCH --job-name=run4_stage0
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --time=00:45:00
#SBATCH --mem=32G
#SBATCH --output=logs/run4_stage0_%j.out
#SBATCH --error=logs/run4_stage0_%j.err
set -euo pipefail

SCRATCH="${SCRATCH:-$HOME/scratch}"
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export VLM_CACHE_ROOT="$HF_HOME"
export PIP_CACHE_DIR="$SCRATCH/.cache/pip"
export TORCH_HOME="$SCRATCH/.cache/torch"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

mkdir -p "$REPO_DIR/logs" "$REPO_DIR/runs" "$SCRATCH/capstone_datasets/run4_cache" "$HF_HOME"

module load anaconda3/2023.03 2>/dev/null || module load python/3.12.5 2>/dev/null || true
module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true

if [ -d "$SCRATCH/vlm_placement_env" ]; then
    source activate "$SCRATCH/vlm_placement_env" 2>/dev/null || export PATH="$SCRATCH/vlm_placement_env/bin:$PATH"
elif [ -d "$SCRATCH/capstone_env" ]; then
    source "$SCRATCH/capstone_env/bin/activate"
fi

# Install Stage-A / B2 optional dependencies once in Stage 0 before 20 workers fan out
pip install --quiet opencv-python-headless pyarrow pyyaml huggingface_hub peft ultralytics
pip install --quiet sam2 || true
pip install --quiet git+https://github.com/hkchengrex/Cutie.git || true

# 1. Extract bundled DexYCB dataset
DEXYCB_TARGET="$SCRATCH/capstone_datasets/dexycb"
if [ ! -d "$DEXYCB_TARGET/20200709-subject-01" ]; then
    mkdir -p "$DEXYCB_TARGET"
    tar -xzf "$REPO_DIR/data/dexycb_pace_labels.tar.gz" -C "$DEXYCB_TARGET"
    tar -xzf "$REPO_DIR/data/dexycb_pace_rgb.tar.gz" -C "$DEXYCB_TARGET"
fi

# 2. Download RFT-reference-trajectory + pre-cache HF/YOLO/SAM2 weights once
python - <<'PY'
import os
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoProcessor, AutoModelForZeroShotObjectDetection, AutoModelForImageTextToText

scratch = os.environ.get("SCRATCH", os.path.expanduser("~/scratch"))
rft_target = os.path.join(scratch, "capstone_datasets", "RFT-reference-trajectory")
os.makedirs(rft_target, exist_ok=True)
snapshot_download(
    repo_id="HenryZ07/RFT-reference-trajectory",
    repo_type="dataset",
    local_dir=rft_target,
    allow_patterns=[
        "meta/*", "logs/*.log", "_shard_v*/*.log", "failure/_shard_v*/*.log",
        "failure at last/meta/*", "failure at last/logs/*.log",
        "data/chunk-000/*.parquet", "failure at last/data/chunk-000/*.parquet",
        "videos/chunk-000/*/*.mp4", "failure at last/videos/chunk-000/*/*.mp4",
    ],
)

for mid, cls in [
    ("IDEA-Research/grounding-dino-tiny", AutoModelForZeroShotObjectDetection),
    ("facebook/dinov2-small", AutoModel),
    ("OpenGVLab/InternVL3-2B-hf", AutoModelForImageTextToText),
]:
    print(f"Pre-caching {mid}...")
    AutoProcessor.from_pretrained(mid)
    cls.from_pretrained(mid)
try:
    from ultralytics import YOLO
    YOLO("yolo11n-seg.pt")
except Exception as e:
    print("YOLO pre-fetch note:", e)
try:
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-tiny")
except Exception as e:
    print("SAM2 native pre-fetch note:", e)
try:
    from transformers import Sam2Model, Sam2Processor
    Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny")
    Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny")
except Exception as e:
    print("SAM2 HF pre-fetch note:", e)
try:
    from hydra.core.global_hydra import GlobalHydra
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
except Exception:
    pass
try:
    from cutie.utils.download_models import download_models_if_needed
    download_models_if_needed()
    from cutie.utils.get_default_model import get_default_model
    _cm = get_default_model()
    del _cm
    print("Cutie pre-fetch OK.")
except Exception as e:
    print("Cutie pre-fetch note:", e)
PY

python "$REPO_DIR/scripts/manifest_tool_run4.py" init --manifest_path "$REPO_DIR/runs/manifest_run4.json"
echo "[Stage 0 COMPLETE] Ready for Stage A 20-parallel SLURM array."
