#!/usr/bin/env bash
# ==============================================================================
# Launch Full Run #4 Parallel PACE Grid (Max 20 Concurrent GPUs, Sleep-Safe DAG)
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 1. Submitting Stage 0 Prep + Weight Cache ==="
J0=$(sbatch --parsable slurm/run4_stage0_prep.sbatch)
echo "  Stage 0 Job ID: $J0"

echo "=== 2. Initializing Manifest & Chaining Stage A (7 Parallel DexYCB Jobs) ==="
python scripts/manifest_tool_run4.py init --manifest_path runs/manifest_run4.json
JA_OUT=$(python scripts/manifest_tool_run4.py submit --stage A --sbatch_script slurm/run4_worker.sbatch --max_parallel 20 --dependency_job_id "$J0")
echo "$JA_OUT"
JA=$(echo "$JA_OUT" | grep -oE '[0-9]+' | tail -n 1)

echo "=== 3. Chaining Stage B0 Sim Cache (4 Front-End Caches) After Stage A ==="
JB0=$(sbatch --parsable --dependency=afterok:${JA} --array=1-4%4 slurm/run4_stage_b0_cache.sbatch)
echo "  Stage B0 Cache Array Job ID: $JB0"

echo "=== 4. Chaining Stage B1 World Model Grid (~45 Jobs, %20 Max Parallel) ==="
JB1_OUT=$(python scripts/manifest_tool_run4.py submit --stage B1 --sbatch_script slurm/run4_worker.sbatch --max_parallel 20 --dependency_job_id "$JB0")
echo "$JB1_OUT"
JB1=$(echo "$JB1_OUT" | grep -oE '[0-9]+' | tail -n 1)

echo "=== 5. Chaining Stage B2 Critic Grid (8 Jobs, %20 Max Parallel) ==="
JB2_OUT=$(python scripts/manifest_tool_run4.py submit --stage B2 --sbatch_script slurm/run4_worker.sbatch --max_parallel 20 --dependency_job_id "$JB0")
echo "$JB2_OUT"
JB2=$(echo "$JB2_OUT" | grep -oE '[0-9]+' | tail -n 1)

echo "=== 6. Chaining Stage B3 Final Statistical Aggregator ==="
JB3=$(sbatch --parsable --dependency=afterany:${JB1}:${JB2} --wrap="python scripts/aggregate_run4.py --runs_root runs" --job-name=run4_agg --time=00:10:00 --mem=8G --output=logs/run4_agg_%j.out)
echo "  Stage B3 Aggregator Job ID: $JB3"

echo ""
echo "[ALL QUEUED] Safe to sleep! Monitor anytime with:"
echo "  squeue -u \$USER"
echo "  python scripts/manifest_tool_run4.py status --manifest_path runs/manifest_run4.json"
echo "  python scripts/manifest_tool_run4.py pause   # pauses remaining pending jobs"
echo "  python scripts/manifest_tool_run4.py resume --stage B1  # resumes remaining failed/pending jobs"
