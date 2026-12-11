#!/usr/bin/env python3
"""
SLURM Array Worker Dispatcher for Run #4 (`slurm/run4_worker.sbatch`)
======================================================================
Maps `SLURM_ARRAY_TASK_ID` (1-based) -> `run_id` inside `RUN4_TASK_LIST`,
honors the `runs/PAUSE` sentinel, checks if already completed, and dispatches
the exact Stage A, B1, or B2 Python runner while trapping failures into manifest.
"""

from __future__ import annotations

import os
import subprocess
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src", "utils"))

from manifest_run4 import ManifestManagerRun4


def main() -> None:
    manifest_path = os.environ["RUN4_MANIFEST"]
    task_list_path = os.environ["RUN4_TASK_LIST"]
    task_idx = int(os.environ.get("SLURM_ARRAY_TASK_ID", "1")) - 1

    mgr = ManifestManagerRun4(manifest_path)
    if mgr.is_paused():
        print(f"[PAUSED] {mgr.pause_flag_path} exists — exiting cleanly without executing.")
        return

    with open(task_list_path, "r", encoding="utf-8") as f:
        run_ids = [ln.strip() for ln in f if ln.strip()]
    if task_idx < 0 or task_idx >= len(run_ids):
        print(f"[SKIP] Task index {task_idx} out of bounds ({len(run_ids)} tasks).")
        return

    run_id = run_ids[task_idx]
    mgr.sync_from_disk()
    r = mgr.get_run(run_id)
    if r is None:
        raise RuntimeError(f"Unknown run_id in manifest: {run_id}")
    if r["status"] == "completed":
        print(f"[SKIP] {run_id} already completed.")
        return

    scratch = os.environ.get("SCRATCH", os.path.expanduser("~/scratch"))
    dex_root = os.path.join(scratch, "capstone_datasets", "dexycb")
    cache_dir = os.path.join(scratch, "capstone_datasets", "run4_cache")
    out_dir = os.path.join(_REPO_ROOT, r["output_dir"])

    st = r["stage"]
    if st == "A":
        cmd = [
            sys.executable, os.path.join(_REPO_ROOT, "scripts", "run_stage_a_dexycb.py"),
            "--run_id", run_id,
            "--method", r["method"],
            "--dex_root", dex_root,
            "--split_path", os.path.join(_REPO_ROOT, "runs", "split_dexycb_65_35.json"),
            "--output_dir", out_dir,
            "--manifest_path", manifest_path,
            "--cross_view", "1" if r.get("cross_view", True) else "0",
        ]
    elif st == "B1":
        cmd = [
            sys.executable, os.path.join(_REPO_ROOT, "scripts", "run_stage_b_wm.py"),
            "--run_id", run_id,
            "--output_dir", out_dir,
            "--manifest_path", manifest_path,
            "--cache_dir", cache_dir,
            "--horizon_sec", str(r["horizon_sec"]),
            "--arch", r["arch"],
            "--data_source", r["data_source"],
            "--perception_slot", r.get("perception_slot", "winner_1"),
            "--cross_view", "1" if r.get("use_cross_view", True) else "0",
            "--noise_mm", str(r.get("noise_mm", 0.0)),
            "--radius_cm", str(r.get("radius_cm", 12.0)),
            "--seed", str(r.get("seed", 42)),
        ]
    elif st == "B2":
        cmd = [
            sys.executable, os.path.join(_REPO_ROOT, "scripts", "run_stage_b_critic.py"),
            "--run_id", run_id,
            "--output_dir", out_dir,
            "--manifest_path", manifest_path,
            "--cache_dir", cache_dir,
            "--critic_variant", r["critic_variant"],
            "--perception_slot", r.get("perception_slot", "winner_1"),
            "--seed", str(r.get("seed", 42)),
        ]
    else:
        raise ValueError(f"Unsupported stage: {st}")

    print(f"[DISPATCH] {run_id}: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        mgr.update_status(run_id, "failed", error_message=f"Exit code {e.returncode}")
        raise


if __name__ == "__main__":
    main()
