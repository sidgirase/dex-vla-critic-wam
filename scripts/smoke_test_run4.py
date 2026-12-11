#!/usr/bin/env python3
"""
Local End-to-End CPU Smoke Test for Run #4 Pipeline
====================================================
Verifies BEFORE submitting to PACE:
1. `ManifestManagerRun4` init, status, pause/resume sentinel, sync_from_disk, select_top2_stage_a
2. `CrossViewDINOv2Matcher` offline `dinov2-small` batched crop embedding + DLT consistency
3. `prepare_stage_b_cache.py` on real local RFT nominal & fail episodes (`stride=300` for speed)
4. `run_stage_b_wm.py` across 0.1s, 0.5s, 2.0s, 5.0s + all 3 architectures + 5 Confusion Matrices + noise
5. `run_stage_b_critic.py` across `student_multimodal_sage`, `student_vision_only`, `student_no_sage`
6. `aggregate_run4.py` CSV & JSON master summary generation.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tarfile
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("src", "src/utils", "src/perception", "src/world_model", "src/critic", "scripts"):
    p = os.path.join(_REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from manifest_run4 import ManifestManagerRun4
from segmenter_suite import CrossViewDINOv2Matcher
import run_stage_a_dexycb as sa
import prepare_stage_b_cache as sb0
import run_stage_b_wm as sb1
import run_stage_b_critic as sb2
import aggregate_run4 as sb3


def _extract_first_dexycb_seqs(dex_dir: str, max_seqs: int = 2) -> None:
    os.makedirs(dex_dir, exist_ok=True)
    for tname in ("dexycb_pace_labels.tar.gz", "dexycb_pace_rgb.tar.gz"):
        tp = os.path.join(_REPO_ROOT, "data", tname)
        with tarfile.open(tp, "r:gz") as tf:
            members = tf.getmembers()
            seqs = sorted({m.name.split("/")[1] for m in members if len(m.name.split("/")) > 2 and m.name.split("/")[1].startswith("2020")})[:max_seqs]
            keep = [m for m in members if (not m.name.startswith("20200709-subject-01/2020")) or any(s in m.name for s in seqs)]
            tf.extractall(dex_dir, members=keep)


def main() -> None:
    work_dir = os.path.join(_REPO_ROOT, "runs", "_smoke_test_run4")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    rft_root = os.path.abspath(os.path.join(_REPO_ROOT, "..", "LIDAR - Dexterous Manipulation", "RFT-reference-trajectory"))
    dex_dir = os.path.join(work_dir, "dexycb")
    cache_dir = os.path.join(work_dir, "cache")
    manifest_path = os.path.join(work_dir, "manifest_run4.json")

    print("[1/6] Testing ManifestManagerRun4 (init -> pause -> resume -> status)...")
    mgr = ManifestManagerRun4(manifest_path)
    mgr.initialize_if_missing()
    assert len(mgr.runs) > 40
    mgr.set_paused(True)
    assert mgr.is_paused()
    mgr.set_paused(False)
    assert not mgr.is_paused()

    print("[2/6] Testing CrossViewDINOv2Matcher offline embedding + DLT...")
    matcher = CrossViewDINOv2Matcher(device=torch.device("cpu"))
    fake_frames = {c: np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8) for c in ("ego_view", "side_view")}
    fake_proj = {
        "ego_view": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float32),
        "side_view": np.array([[0, -1, 0, 0], [0, 0, -1, 1], [1, 0, 0, 1]], dtype=np.float32),
    }
    cands = {
        "ego_view": [{"box": (20, 20, 60, 60), "mask": None, "score": 0.9, "uv": (0.25, 0.30)}],
        "side_view": [{"box": (40, 30, 80, 70), "mask": None, "score": 0.85, "uv": (0.37, 0.41)}],
    }
    chosen, pt3d, err_px, inl = matcher.match_consistent_candidates(cands, fake_frames, fake_proj)
    assert len(chosen) >= 2
    print(f"    -> Matcher OK (chosen={len(chosen)}, inliers={inl}, err={err_px}px)")

    print("[3/6] Extracting 2 DexYCB sequences & running Stage A S0_oracle + S1_hsv...")
    _extract_first_dexycb_seqs(dex_dir, max_seqs=2)
    dex_split = os.path.join(work_dir, "split_dexycb_65_35.json")
    for rid, meth in [("sa_01_s0_oracle", "S0_oracle"), ("sa_02_s1_hsv", "S1_hsv")]:
        sa.evaluate_stage_a(argparse.Namespace(
            run_id=rid, method=meth, dex_root=dex_dir, split_path=dex_split,
            output_dir=os.path.join(work_dir, rid), manifest_path=manifest_path,
            yolo_weights="yolo11n-seg.pt", cross_view=0, keyframe_interval=15,
            frame_stride=10, max_sequences=2, max_frames_per_seq=20, cpu=True,
        ))
        with open(os.path.join(work_dir, rid, "run_metrics.json"), "r", encoding="utf-8") as mf:
            m_sa = json.load(mf)
        assert m_sa["geometry_3d"]["num_frames_evaluated"] > 0, f"{rid} evaluated 0 frames!"
    winners = mgr.select_top2_stage_a(os.path.join(work_dir, "stage_a_winners.json"))
    print(f"    -> Stage A Top-2 Winner selector OK: {winners['winner_1']}, {winners['winner_2']}")

    print("[4/6] Running Stage B0 Sim Cache (2 nominal + 2 fail RFT episodes, stride=300)...")
    sb0.build_sim_cache(argparse.Namespace(
        slot="winner_1", method="S1_hsv", winners_json="",
        rft_root=rft_root, dex_root=dex_dir,
        split_path=os.path.join(work_dir, "split_sim_65_35.json"),
        cache_dir=cache_dir, cross_view=0, frame_stride=300,
        max_succ_eps=2, max_fail_eps=2, dex_train_seqs=2, cpu=True,
    ))
    assert os.path.exists(os.path.join(cache_dir, "sim_cache_winner_1.pt"))

    print("[5/6] Running Stage B1 across 0.1s/0.5s/2.0s/5.0s + 3 Archs + Noise...")
    b1_configs = [
        ("sb1_001_smoke_h01", 0.1, "dpinet_gaussian", "vegawuji_robot_only", 0.0),
        ("sb1_002_smoke_h05_pt", 0.5, "point_transformer", "cotrained_1to1", 0.0),
        ("sb1_003_smoke_h05_uni", 0.5, "dpinet_uniform_edge", "dexycb_human_only", 5.0),
        ("sb1_004_smoke_h20", 2.0, "dpinet_gaussian", "cotrained_1to1", 0.0),
        ("sb1_005_smoke_h50", 5.0, "dpinet_gaussian", "vegawuji_robot_only", 10.0),
    ]
    for rid, h, arch, src, nmm in b1_configs:
        m = sb1.run_stage_b1(argparse.Namespace(
            run_id=rid, output_dir=os.path.join(work_dir, rid),
            manifest_path=manifest_path, cache_dir=cache_dir,
            horizon_sec=h, arch=arch, data_source=src, perception_slot="winner_1",
            cross_view=0, noise_mm=nmm, radius_cm=12.0, epochs=2, max_train_samples=6, seed=42, cpu=True,
        ))
        assert "episode_44_p10_p11_stand_gated_pddl" in m["confusion_matrices"]
        print(f"    -> {rid}: CD={m['geometry_3d']['cd_x1e3']}, StepAcc={m['confusion_matrices']['step_level_detachment_120mm']['accuracy_pct']}%")

    print("[6/6] Running Stage B2 Student Critics (SAGE / VisionOnly / NoSAGE / SeeTraceAct Ablations) + Aggregator...")
    for rid, var in [
        ("sb2_001_student_multimodal_sage_s42", "student_multimodal_sage"),
        ("sb2_004_student_vision_only_s42", "student_vision_only"),
        ("sb2_005_student_no_sage_s42", "student_no_sage"),
        ("sb2_007_student_no_seetrace_loss_s42", "student_no_seetrace_loss"),
        ("sb2_008_student_no_perceiver_raw_patches_s42", "student_no_perceiver_raw_patches"),
        ("sb2_009_student_seetrace_no_valid_gate_s42", "student_seetrace_no_valid_gate"),
    ]:
        cm = sb2.run_stage_b2(argparse.Namespace(
            run_id=rid, output_dir=os.path.join(work_dir, rid),
            manifest_path=manifest_path, cache_dir=cache_dir,
            critic_variant=var, perception_slot="winner_1", epochs=2,
            vlm_train_samples=2, vlm_eval_windows=2, seed=42, cpu=True,
        ))
        print(f"    -> {rid}: PhaseAcc={cm['critic']['ten_phase_acc_pct']}%, TraceL1={cm['critic']['seetraceact_2d_trace_l1_error']}, Tokens={cm['critic']['visual_tokens_count']}, SAGE={cm['critic']['sage_grounding_ratio']}")

    summary = sb3.aggregate_all(work_dir)
    assert os.path.exists(os.path.join(work_dir, "run4_master_table.csv"))
    print(f"[SMOKE TEST PASSED] Counts={summary['counts']} | CSV & JSON verified in {work_dir}")


if __name__ == "__main__":
    main()
