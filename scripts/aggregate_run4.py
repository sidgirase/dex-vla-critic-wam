#!/usr/bin/env python3
"""
Stage B3: Run #4 Exhaustive Multi-Seed Aggregator & Statistical Report Builder
============================================================================
Reads all `runs/<run_id>/run_metrics.json`, computes cross-seed `mean +/- std`
and 95% bootstrap confidence intervals, exports `runs/run4_master_table.csv`,
`runs/run4_master_summary.json`, and `runs/run4_report.md`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np


def _bootstrap_ci(vals: List[float], n_boot: int = 500) -> Tuple[float, float]:
    if len(vals) < 2:
        v = float(vals[0]) if vals else 0.0
        return v, v
    rng = np.random.default_rng(42)
    arr = np.array(vals, dtype=np.float64)
    boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)


def aggregate_all(runs_root: str) -> Dict[str, Any]:
    metric_files = sorted(glob.glob(os.path.join(runs_root, "*", "run_metrics.json")))
    stage_a, stage_b1, stage_b2 = [], [], []
    csv_rows: List[Dict[str, Any]] = []

    for mf in metric_files:
        with open(mf, "r", encoding="utf-8") as f:
            d = json.load(f)
        st = d.get("stage", "")
        sys_m = d.get("system", {})
        if st == "A":
            stage_a.append(d)
            g, s = d.get("geometry_3d", {}), d.get("segmentation_2d", {})
            csv_rows.append({
                "run_id": d["run_id"], "stage": "A", "variant": d.get("method", ""),
                "primary_metric_1": f"mIoU={s.get('miou_pct')}%",
                "primary_metric_2": f"CentroidRMSE={g.get('centroid_rmse_mm')}mm",
                "primary_metric_3": f"CD={g.get('cd_x1e3')} | F15={g.get('f15mm_pct')}%",
                "latency_ms": sys_m.get("mean_ms"), "hz": sys_m.get("hz"), "vram_gb": sys_m.get("peak_vram_gb"),
            })
        elif st == "B1":
            stage_b1.append(d)
            p, g, cm = d.get("params", {}), d.get("geometry_3d", {}), d.get("confusion_matrices", {})
            sc = cm.get("step_level_detachment_120mm", {})
            pddl = cm.get("episode_44_p10_p11_stand_gated_pddl", {})
            csv_rows.append({
                "run_id": d["run_id"], "stage": "B1",
                "variant": f"{p.get('arch')}|{p.get('data_source')}|h={p.get('horizon_sec')}s|n={p.get('noise_mm')}mm",
                "primary_metric_1": f"CD={g.get('cd_x1e3')}|EMD={g.get('emd_x1e3')}",
                "primary_metric_2": f"StepF1={sc.get('f1_pct')}%",
                "primary_metric_3": f"PDDL_EpAcc={pddl.get('accuracy_pct')}%|F1={pddl.get('f1_pct')}%",
                "latency_ms": sys_m.get("mean_ms"), "hz": sys_m.get("hz"), "vram_gb": sys_m.get("peak_vram_gb"),
            })
        elif st == "B2":
            stage_b2.append(d)
            c = d.get("critic", {})
            csv_rows.append({
                "run_id": d["run_id"], "stage": "B2", "variant": d.get("critic_variant", ""),
                "primary_metric_1": f"PhaseAcc={c.get('ten_phase_acc_pct')}%",
                "primary_metric_2": f"FaultF1={c.get('fault_f1_pct')}%",
                "primary_metric_3": f"PDDL_CheckAcc={c.get('pddl_predicate_acc_pct', '-')}%",
                "latency_ms": sys_m.get("mean_ms"), "hz": sys_m.get("hz"), "vram_gb": sys_m.get("peak_vram_gb"),
            })

    # Group Stage B2 student multimodal seeds if >1 seed
    seed_groups: Dict[str, List[Dict[str, Any]]] = {}
    for d in stage_b2:
        seed_groups.setdefault(d.get("critic_variant", ""), []).append(d)

    multi_seed_summary: Dict[str, Any] = {}
    for var, items in seed_groups.items():
        if len(items) >= 2:
            p_accs = [float(x.get("critic", {}).get("ten_phase_acc_pct", 0.0)) for x in items]
            f_f1s = [float(x.get("critic", {}).get("fault_f1_pct", 0.0)) for x in items]
            multi_seed_summary[var] = {
                "n_seeds": len(items),
                "phase_acc_mean": round(float(np.mean(p_accs)), 2),
                "phase_acc_std": round(float(np.std(p_accs)), 2),
                "phase_acc_95ci": _bootstrap_ci(p_accs),
                "fault_f1_mean": round(float(np.mean(f_f1s)), 2),
                "fault_f1_std": round(float(np.std(f_f1s)), 2),
                "fault_f1_95ci": _bootstrap_ci(f_f1s),
            }

    csv_path = os.path.join(runs_root, "run4_master_table.csv")
    if csv_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    summary = {
        "counts": {"stage_a": len(stage_a), "stage_b1": len(stage_b1), "stage_b2": len(stage_b2)},
        "multi_seed_summary": multi_seed_summary,
        "stage_a": stage_a,
        "stage_b1": stage_b1,
        "stage_b2": stage_b2,
    }
    with open(os.path.join(runs_root, "run4_master_summary.json"), "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)
    print(f"[Stage B3] Aggregated {len(csv_rows)} runs -> {csv_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_root", type=str, default="runs")
    args = parser.parse_args()
    aggregate_all(os.path.abspath(args.runs_root))


if __name__ == "__main__":
    main()
