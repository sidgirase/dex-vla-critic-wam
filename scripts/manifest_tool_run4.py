#!/usr/bin/env python3
"""
CLI Controller for Run #4 Resumable 20-Parallel PACE SLURM Experiment Grid
=========================================================================
Supports: init, status, pending, submit, pause, resume, select-top2
Pure Python stdlib (zero external dependencies for fast login-node control).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.utils.manifest_run4 import ManifestManagerRun4


def _submit_array_or_jobs(
    mgr: ManifestManagerRun4,
    stage: str,
    sbatch_script: str,
    max_parallel: int,
    dependency_job_id: str = "",
) -> None:
    is_pool = stage == "POOL"
    pending = mgr.get_pending_runs(stages=("B1", "B2")) if is_pool else mgr.get_pending_runs(stage=stage)
    if not pending:
        print(f"[Stage {stage}] Zero pending/failed runs — nothing to submit.")
        return
    if mgr.is_paused():
        print(f"[PAUSED] Sentinel {mgr.pause_flag_path} exists. Run `resume` to clear pause and submit.")
        return

    task_list_path = os.path.join(mgr.runs_root, f"stage_{stage}_pending_ids.txt")
    with open(task_list_path, "w", encoding="utf-8") as f:
        for r in pending:
            f.write(r["run_id"] + "\n")

    n_jobs = min(len(pending), max(1, max_parallel)) if is_pool else len(pending)
    array_spec = f"1-{n_jobs}%{max(1, max_parallel)}"
    worker_mode = "pool" if is_pool else "single"
    export_vars = (
        f"ALL,RUN4_STAGE={stage},RUN4_WORKER_MODE={worker_mode},RUN4_POOL_STAGES=B1,B2,"
        f"RUN4_MANIFEST={os.path.abspath(mgr.manifest_path)},RUN4_TASK_LIST={os.path.abspath(task_list_path)}"
    )
    cmd = [
        "sbatch",
        f"--job-name=run4_{stage}",
        f"--array={array_spec}",
        f"--export={export_vars}",
    ]
    if dependency_job_id:
        cmd.append(f"--dependency=afterok:{dependency_job_id}")
    if os.environ.get("PACE_ACCOUNT"):
        cmd.append(f"--account={os.environ['PACE_ACCOUNT']}")
    if os.environ.get("PACE_QOS"):
        cmd.append(f"--qos={os.environ['PACE_QOS']}")
    cmd.append(sbatch_script)

    label = f"{n_jobs} pool workers for {len(pending)} B1+B2 runs" if is_pool else f"{n_jobs} jobs"
    print(f"[Stage {stage}] Submitting SLURM array {array_spec} ({label}) via {sbatch_script} ...")
    try:
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"[SBATCH ERROR] stdout={e.stdout!r} stderr={e.stderr!r}", file=sys.stderr)
        raise
    print(f"  -> {res.stdout.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run #4 Manifest & 20-Parallel PACE SLURM Manager")
    parser.add_argument(
        "action",
        choices=["init", "status", "pending", "submit", "pause", "resume", "select-top2"],
        default="status",
        nargs="?",
    )
    parser.add_argument("--manifest_path", type=str, default="runs/manifest_run4.json")
    parser.add_argument("--stage", type=str, default="A", choices=["A", "B1", "B2", "POOL"])
    parser.add_argument("--sbatch_script", type=str, default="slurm/run4_worker.sbatch")
    parser.add_argument("--max_parallel", type=int, default=20)
    parser.add_argument("--dependency_job_id", type=str, default="")
    args = parser.parse_args()

    mgr = ManifestManagerRun4(args.manifest_path)

    if args.action == "init":
        mgr.initialize_if_missing()
        print(f"Initialized {args.manifest_path} with {len(mgr.runs)} total runs.")
        print(mgr.render_summary())
    elif args.action == "status":
        mgr.initialize_if_missing()
        print(mgr.render_summary())
    elif args.action == "pending":
        mgr.initialize_if_missing()
        pend = mgr.get_pending_runs(stages=("B1", "B2")) if args.stage == "POOL" else mgr.get_pending_runs(stage=args.stage)
        print(f"Stage {args.stage} pending/failed ({len(pend)}):")
        for r in pend:
            print(f"  - {r['run_id']}")
    elif args.action == "pause":
        mgr.initialize_if_missing()
        mgr.set_paused(True)
        print(f"[PAUSED] Created {mgr.pause_flag_path}. Queued tasks will exit cleanly before starting.")
    elif args.action == "resume":
        mgr.initialize_if_missing()
        mgr.set_paused(False)
        mgr.reset_failed_to_pending(stages=("B1", "B2") if args.stage == "POOL" else (args.stage,))
        _submit_array_or_jobs(mgr, args.stage, args.sbatch_script, args.max_parallel, args.dependency_job_id)
    elif args.action == "submit":
        mgr.initialize_if_missing()
        _submit_array_or_jobs(mgr, args.stage, args.sbatch_script, args.max_parallel, args.dependency_job_id)
    elif args.action == "select-top2":
        mgr.initialize_if_missing()
        winners = mgr.select_top2_stage_a()
        print(json.dumps(winners, indent=2))


if __name__ == "__main__":
    main()
