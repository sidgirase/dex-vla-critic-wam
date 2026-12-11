#!/usr/bin/env python3
"""
Stage B0: Shared Simulation + DexYCB Particle/Vision Cache Extractor
====================================================================
Runs ONCE per perception front-end (`winner_1`, `winner_2`, `top1_dinov1_ref`, `hsv_ref`)
across the strict 65% / 35% episode-disjoint split (`84` train / `44` test episodes),
saving unified visual targets at `dt in {0.1, 0.5, 2.0, 5.0} s`, `stand_dist_mm`,
zero-leakage `proprio_114`, and compact `96x128` RGB critic frames to `$SCRATCH`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("scripts", "src", "src/perception", "src/world_model", "src/utils"):
    p = os.path.join(_REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dexycb_multiview_loader import DexYCBMultiViewReconstructor
from vega_urdf_multiview_reconstructor import ExactVegaWujiURDFKinematics
from segmenter_suite import MultiMethodSegmenter
from run_comprehensive_benchmarks import (
    get_phase_index_for_frame,
    parse_episode_log_phase_steps,
    reconstruct_3d_objects_multiview_and_fk,
    sample_cylinder_particles,
)


STAND_FIXTURE_XYZ = np.array([0.05, 0.48, 0.94], dtype=np.float32)


def build_or_load_sim_split(
    rft_root: str, split_path: str, train_frac: float = 0.65, max_succ: int = 58, max_fail: int = 70
) -> Dict[str, Any]:
    if os.path.exists(split_path):
        with open(split_path, "r", encoding="utf-8") as f:
            return json.load(f)
    succ_pqs = sorted(glob.glob(os.path.join(rft_root, "data", "chunk-000", "*.parquet")))[:max_succ]
    fail_pqs = sorted(glob.glob(os.path.join(rft_root, "failure at last", "data", "chunk-000", "*.parquet")))[:max_fail]
    n_s = max(1, int(round(train_frac * len(succ_pqs)))) if len(succ_pqs) > 1 else len(succ_pqs)
    n_f = max(1, int(round(train_frac * len(fail_pqs)))) if len(fail_pqs) > 1 else len(fail_pqs)
    split = {
        "train_succ": [os.path.basename(p) for p in succ_pqs[:n_s]],
        "test_succ": [os.path.basename(p) for p in succ_pqs[n_s:]],
        "train_fail": [os.path.basename(p) for p in fail_pqs[:n_f]],
        "test_fail": [os.path.basename(p) for p in fail_pqs[n_f:]],
    }
    os.makedirs(os.path.dirname(os.path.abspath(split_path)), exist_ok=True)
    tmp_split = f"{split_path}.tmp.{os.getpid()}"
    with open(tmp_split, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    os.replace(tmp_split, split_path)
    return split


def _seg_out_to_vis24_and_info(
    seg_res: Dict[str, Any], frames_by_cam: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, Dict[str, Any]]:
    cam_order = ("ego_view", "side_view", "left_wrist_view", "right_wrist_view")
    feats: List[float] = []
    seg_info: Dict[str, Any] = {
        "_triangulation": {
            "pip_reproj_px": float(seg_res.get("reproj_px", 999.0)),
            "pip_inliers": int(seg_res.get("inliers", 0)),
        }
    }
    for cam in cam_order:
        img = frames_by_cam[cam]
        oh, ow = img.shape[:2]
        d = seg_res["per_cam"].get(cam, {})
        m = d.get("mask")
        u, v = d.get("uv", (0.5, 0.5))
        area = min(1.0, float((m > 0).sum()) / (0.05 * oh * ow)) if (m is not None) else 0.0
        feats.extend([float(u), float(v), area, 0.5, 0.5, 0.0])
        seg_info[cam] = {"pipette": {"mask": m, "bbox": d.get("box"), "centroid_uv": (u * ow, v * oh)}}
    return np.array(feats, dtype=np.float32), seg_info


def build_sim_cache(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.cache_dir, exist_ok=True)

    # Resolve method name from stage_a_winners.json if slot requested
    method = args.method
    if args.winners_json and os.path.exists(args.winners_json):
        with open(args.winners_json, "r", encoding="utf-8") as f:
            w = json.load(f)
        if args.slot in w:
            method = w[args.slot]

    print(f"[Stage B0] Building sim cache slot={args.slot} method={method} cross_view={args.cross_view}", flush=True)

    kin = ExactVegaWujiURDFKinematics(os.path.join(_REPO_ROOT, "assets", "vega_u_wuji_hand2.urdf"))
    seg = MultiMethodSegmenter(method=method, device=device, use_cross_view=bool(args.cross_view), keyframe_interval=15)
    split = build_or_load_sim_split(
        args.rft_root, args.split_path, train_frac=0.65, max_succ=args.max_succ_eps, max_fail=args.max_fail_eps
    )

    train_names = set(split["train_succ"] + split["train_fail"])
    succ_pqs = sorted(glob.glob(os.path.join(args.rft_root, "data", "chunk-000", "*.parquet")))[: args.max_succ_eps]
    fail_pqs = sorted(glob.glob(os.path.join(args.rft_root, "failure at last", "data", "chunk-000", "*.parquet")))[: args.max_fail_eps]
    all_eps = [(p, False) for p in succ_pqs] + [(p, True) for p in fail_pqs]

    cam_map = {
        "ego_view": "observation.images.ego_view",
        "side_view": "observation.images.side_view",
        "left_wrist_view": "observation.images.left_wrist_view",
        "right_wrist_view": "observation.images.right_wrist_view",
    }

    # Offsets in frames @ 30 Hz: 0 (0.0s), 3 (0.1s), 15 (0.5s), 30 (1.0s), 45 (1.5s), 60 (2.0s),
    # 75 (2.5s), 90 (3.0s), 105 (3.5s), 120 (4.0s), 135 (4.5s), 150 (5.0s)
    needed_offsets = (0, 3, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150)

    train_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    critic_train: List[Dict[str, Any]] = []
    critic_test: List[Dict[str, Any]] = []
    reproj_list, inlier_list = [], []

    for ep_uid, (pq_path, is_fail) in enumerate(all_eps):
        ep_base = os.path.basename(pq_path)
        m_ep = re.search(r"episode_(\d+)\.parquet", ep_base)
        ep_num = int(m_ep.group(1)) if m_ep else ep_uid
        ep_name = f"{'fail' if is_fail else 'succ'}_{ep_num:03d}"
        is_train = ep_base in train_names
        vid_root = os.path.join(args.rft_root, "failure at last", "videos", "chunk-000") if is_fail else os.path.join(args.rft_root, "videos", "chunk-000")
        mp4_name = ep_base.replace(".parquet", ".mp4")

        caps = {c: cv2.VideoCapture(os.path.join(vid_root, folder, mp4_name)) for c, folder in cam_map.items()}
        if not all(cap.isOpened() for cap in caps.values()):
            for cap in caps.values():
                cap.release()
            continue

        states = np.array(pq.read_table(pq_path, columns=["observation.state"])["observation.state"].to_pylist(), dtype=np.float32)
        total_f = len(states)
        log_bounds = parse_episode_log_phase_steps(args.rft_root, ep_num, total_f, is_fail)

        # Anchor ticks spaced by frame_stride (default 45 = 1.5s)
        anchors = set(range(0, max(1, total_f - 16), args.frame_stride))
        wanted_frames = set()
        for a in anchors:
            for off in needed_offsets:
                if a + off < total_f:
                    wanted_frames.add(a + off)

        seg.reset_sequence()
        obs_by_frame: Dict[int, Dict[str, Any]] = {}
        f_idx = 0
        while f_idx < total_f:
            frames = {}
            ok = True
            for c, cap in caps.items():
                ret, img = cap.read()
                if not ret:
                    ok = False
                    break
                if f_idx in wanted_frames:
                    frames[c] = img
            if not ok:
                break

            if f_idx in wanted_frames:
                q_t = states[f_idx]
                q_next = states[min(f_idx + 15, total_f - 1)]
                q_vel = (q_next - q_t) * 2.0
                fk = kin.extract_articulated_hand_keypoints_and_particles(q_t)
                rl, ll = fk["right_hand_links_3d"], fk["left_hand_links_3d"]
                rc, lc = 0.5 * (rl[4] + rl[8]), 0.5 * (ll[4] + ll[8])
                r_curl, l_curl = float(np.mean(q_t[34:54])), float(np.mean(q_t[7:27]))
                anchor = rc if r_curl >= l_curl else lc
                proj_t = kin.compute_calibrated_4cam_projections(fk["transforms_all"])

                seg_res = seg.segment_tick(
                    frames,
                    proj_map=proj_t,
                    prompt_text="pipette . syringe . vial . tube .",
                    hand_anchor_xyz=anchor,
                    hsv_preset="sim",
                    norm_coords=True,
                )
                vis_24, seg_info = _seg_out_to_vis24_and_info(seg_res, frames)
                pip_xyz, pip_ax, tub_xyz, _ = reconstruct_3d_objects_multiview_and_fk(kin, fk, vis_24, seg_info)
                pip_p = sample_cylinder_particles(pip_xyz, pip_ax, radius=0.008, length=0.14, n_pts=65)
                tub_p = sample_cylinder_particles(tub_xyz, np.array([0.0, 0.0, 1.0], dtype=np.float32), radius=0.010, length=0.08, n_pts=35)
                obj_p = np.vstack([pip_p, tub_p]).astype(np.float32)

                if seg_res["reproj_px"] < 900.0:
                    reproj_list.append(seg_res["reproj_px"])
                    inlier_list.append(seg_res["inliers"])

                stand_dist_mm = float(np.linalg.norm(pip_xyz - STAND_FIXTURE_XYZ) * 1000.0)
                obs_by_frame[f_idx] = {
                    "hand_p": fk["hand_particles"].astype(np.float32),
                    "obj_p": obj_p,
                    "caging_xyz": (rc if float(np.linalg.norm(pip_xyz - rc)) <= float(np.linalg.norm(pip_xyz - lc)) else lc).astype(np.float32),
                    "stand_dist_mm": stand_dist_mm,
                    "reproj_px": float(seg_res["reproj_px"]),
                    "inliers": int(seg_res["inliers"]),
                    "phase_idx": int(get_phase_index_for_frame(f_idx, total_f, log_bounds)),
                }

                if f_idx in anchors:
                    obs6 = np.array([
                        r_curl, l_curl, float(np.linalg.norm(rl[0] - ll[0])),
                        float(np.linalg.norm(anchor - STAND_FIXTURE_XYZ)),
                        float(np.linalg.norm(q_vel)),
                        float(0.5 * (vis_24[1] + vis_24[7])),
                    ], dtype=np.float32)
                    prop114 = np.concatenate([q_t, q_vel, obs6]).astype(np.float32)
                    imgs_96 = {
                        c: cv2.resize(cv2.cvtColor(frames[c], cv2.COLOR_BGR2RGB), (128, 96)).transpose(2, 0, 1)
                        for c in cam_map
                    }
                    c_item = {
                        "ep_name": ep_name,
                        "is_fail": bool(is_fail),
                        "f_idx": f_idx,
                        "phase_idx": obs_by_frame[f_idx]["phase_idx"],
                        "fault_label": (2 if (is_fail and obs_by_frame[f_idx]["phase_idx"] >= 7) else 0),
                        "proprio_114": prop114,
                        "imgs_uint8": imgs_96,
                        "stand_dist_mm": stand_dist_mm,
                        "uv_curr": (float(vis_24[0]), float(vis_24[1]), 1.0 if vis_24[2] > 0.005 else 0.0),
                    }
                    (critic_train if is_train else critic_test).append(c_item)
            f_idx += 1

        for cap in caps.values():
            cap.release()

        # Populate SeeTraceAct future 2D end-effector trace supervision (4 steps ahead within this episode)
        target_c_list = critic_train if is_train else critic_test
        ep_c_items = [c for c in target_c_list if c["ep_name"] == ep_name]
        for idx_c, s_c in enumerate(ep_c_items):
            fut_uv, fut_val = [], []
            for st_a in (0, 1, 2, 3):
                j_c = min(idx_c + st_a, len(ep_c_items) - 1)
                uk, vk, okk = ep_c_items[j_c]["uv_curr"]
                fut_uv.extend([uk, vk])
                fut_val.append(okk)
            s_c["trace_target_8"] = np.array(fut_uv, dtype=np.float32)
            s_c["trace_valid_4"] = np.array(fut_val, dtype=np.float32)

        # Package consistent visual multi-horizon chains for each anchor
        for a in sorted(anchors):
            if a not in obs_by_frame or (a + 15) not in obs_by_frame:
                continue
            cur = obs_by_frame[a]
            steps_05s = []
            for k in range(1, 11):
                fk_idx = a + 15 * k
                if fk_idx in obs_by_frame:
                    steps_05s.append(obs_by_frame[fk_idx])
                else:
                    break
            rec = {
                "ep_name": ep_name,
                "is_fail": bool(is_fail),
                "f_idx": a,
                "phase_idx": cur["phase_idx"],
                "hand_p": cur["hand_p"],
                "obj_p": cur["obj_p"],
                "stand_dist_mm": cur["stand_dist_mm"],
                "reproj_px": cur["reproj_px"],
                "inliers": cur["inliers"],
                "h_01s": obs_by_frame.get(a + 3),
                "steps_05s": steps_05s,  # length up to 10 -> covers 0.5s (1), 2.0s (4), 5.0s (10) consistently!
            }
            (train_records if is_train else test_records).append(rec)

    # Also build cached DexYCB 65% human training transitions if DexYCB exists
    dex_records: List[Dict[str, Any]] = []
    if os.path.exists(args.dex_root):
        dex_recon = DexYCBMultiViewReconstructor(args.dex_root, num_hand_particles=60, num_obj_particles=100)
        dex_raw = dex_recon.extract_particle_transitions(max_sequences=args.dex_train_seqs, frame_stride=2, use_visual_hull_rgb_only=False)
        for it in dex_raw:
            dex_records.append({
                "hand_p": it["hand_p"].astype(np.float32),
                "obj_p": it["obj_p"].astype(np.float32),
                "hand_disp_05s": it["hand_disp"].astype(np.float32),
                "next_obj_p_05s": it["next_obj_p"].astype(np.float32),
            })

    out_pt = os.path.join(args.cache_dir, f"sim_cache_{args.slot}.pt")
    torch.save({
        "slot": args.slot,
        "method": method,
        "cross_view": bool(args.cross_view),
        "train_records": train_records,
        "test_records": test_records,
        "critic_train": critic_train,
        "critic_test": critic_test,
        "dexycb_train": dex_records,
        "stats": {
            "train_eps": len({r["ep_name"] for r in train_records}),
            "test_eps": len({r["ep_name"] for r in test_records}),
            "train_samples": len(train_records),
            "test_samples": len(test_records),
            "dexycb_samples": len(dex_records),
            "mean_reproj_px": round(float(np.mean(reproj_list)), 2) if reproj_list else 0.0,
            "mean_inlier_cams": round(float(np.mean(inlier_list)), 2) if inlier_list else 0.0,
            "wall_sec": round(time.perf_counter() - t0, 2),
        },
    }, out_pt)
    print(f"[Stage B0 DONE] Saved {out_pt} ({len(train_records)} train / {len(test_records)} test, {round(time.perf_counter() - t0, 1)}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B0 Cache Extractor")
    parser.add_argument("--slot", type=str, default="winner_1")
    parser.add_argument("--method", type=str, default="S5_gdino_sam2")
    parser.add_argument("--winners_json", type=str, default="runs/stage_a_winners.json")
    parser.add_argument("--rft_root", type=str, default=os.path.join(os.path.expanduser("~"), "scratch", "capstone_datasets", "RFT-reference-trajectory"))
    parser.add_argument("--dex_root", type=str, default=os.path.join(os.path.expanduser("~"), "scratch", "capstone_datasets", "dexycb"))
    parser.add_argument("--split_path", type=str, default="runs/split_sim_65_35.json")
    parser.add_argument("--cache_dir", type=str, default=os.path.join(os.path.expanduser("~"), "scratch", "capstone_datasets", "run4_cache"))
    parser.add_argument("--cross_view", type=int, default=1)
    parser.add_argument("--frame_stride", type=int, default=45)
    parser.add_argument("--max_succ_eps", type=int, default=58)
    parser.add_argument("--max_fail_eps", type=int, default=70)
    parser.add_argument("--dex_train_seqs", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    build_sim_cache(args)


if __name__ == "__main__":
    main()
