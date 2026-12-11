#!/usr/bin/env python3
"""
SLURM Array Worker Dispatcher for Run #4 (`slurm/run4_worker.sbatch`)
======================================================================
Supports both:
- `single` mode (`Stage A`): maps `SLURM_ARRAY_TASK_ID` (1-based) -> `run_id` in `RUN4_TASK_LIST`
- `pool` mode (`Stage B1,B2`): 20 persistent GPU workers atomically claim and execute
  all pending runs via `flock` (stays well below PACE's 50-job QOS submit cap).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any, Dict, List

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src", "utils"))

from manifest_run4 import ManifestManagerRun4


def _build_cmd(r: Dict[str, Any], manifest_path: str, scratch: str) -> List[str]:
    run_id = r["run_id"]
    dex_root = os.path.join(scratch, "capstone_datasets", "dexycb")
    cache_dir = os.path.join(scratch, "capstone_datasets", "run4_cache")
    out_dir = os.path.join(_REPO_ROOT, r["output_dir"])
    st = r["stage"]

    if st == "A":
        return [
            sys.executable, os.path.join(_REPO_ROOT, "scripts", "run_stage_a_dexycb.py"),
            "--run_id", run_id,
            "--method", r["method"],
            "--dex_root", dex_root,
            "--split_path", os.path.join(_REPO_ROOT, "runs", "split_dexycb_65_35.json"),
            "--output_dir", out_dir,
            "--manifest_path", manifest_path,
            "--cross_view", "1" if r.get("cross_view", True) else "0",
        ]
    if st == "B1":
        return [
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
    if st == "B2":
        return [
            sys.executable, os.path.join(_REPO_ROOT, "scripts", "run_stage_b_critic.py"),
            "--run_id", run_id,
            "--output_dir", out_dir,
            "--manifest_path", manifest_path,
            "--cache_dir", cache_dir,
            "--critic_variant", r["critic_variant"],
            "--perception_slot", r.get("perception_slot", "winner_1"),
            "--seed", str(r.get("seed", 42)),
        ]
    raise ValueError(f"Unsupported stage: {st}")


def _run_pool_mode(mgr: ManifestManagerRun4, manifest_path: str, scratch: str) -> None:
    t0 = time.monotonic()
    stages = tuple(s.strip() for s in os.environ.get("RUN4_POOL_STAGES", "B1,B2").split(",") if s.strip())
    max_sec = int(os.environ.get("RUN4_POOL_MAX_SEC", "5400"))
    arr_id = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", str(os.getpid())))
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    worker_tag = f"{arr_id}_{task_id}"
    print(f"[POOL WORKER {worker_tag}] Started for stages={stages}, wall_budget={max_sec}s", flush=True)

    while True:
        if mgr.is_paused():
            print(f"[POOL WORKER {worker_tag}] Pause sentinel detected — exiting cleanly.", flush=True)
            break
        elapsed = time.monotonic() - t0
        if elapsed > max_sec:
            print(f"[POOL WORKER {worker_tag}] Elapsed {int(elapsed)}s > {max_sec}s budget — exiting cleanly.", flush=True)
            break
        r = mgr.claim_next_pending(stages=stages, worker_tag=worker_tag)
        if r is None:
            print(f"[POOL WORKER {worker_tag}] No pending runs remaining — done.", flush=True)
            break

        run_id = r["run_id"]
        cmd = _build_cmd(r, manifest_path, scratch)
        print(f"[DISPATCH {worker_tag}] {run_id}: {' '.join(cmd)}", flush=True)
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR {worker_tag}] {run_id} exited with {e.returncode}", flush=True)
            mgr.update_status(run_id, "failed", error_message=f"Exit code {e.returncode}")


def main() -> None:
    manifest_path = os.environ["RUN4_MANIFEST"]
    scratch = os.environ.get("SCRATCH", os.path.expanduser("~/scratch"))
    mgr = ManifestManagerRun4(manifest_path)

    if mgr.is_paused():
        print(f"[PAUSED] {mgr.pause_flag_path} exists — exiting cleanly without executing.")
        return

    if os.environ.get("RUN4_WORKER_MODE", "single") == "pool":
        _run_pool_mode(mgr, manifest_path, scratch)
        return

    task_list_path = os.environ["RUN4_TASK_LIST"]
    task_idx = int(os.environ.get("SLURM_ARRAY_TASK_ID", "1")) - 1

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

    cmd = _build_cmd(r, manifest_path, scratch)
    print(f"[DISPATCH] {run_id}: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        mgr.update_status(run_id, "failed", error_message=f"Exit code {e.returncode}")
        raise


if __name__ == "__main__":
    main()
