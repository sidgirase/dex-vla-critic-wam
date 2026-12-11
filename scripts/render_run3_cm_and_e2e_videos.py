"""
Renders 6 Light-Theme H.264 End-to-End Run #3 Demo Videos Directly from Real PACE `.pt` Checkpoints
====================================================================================================
1. `run3_vid1_fastdino_segmenter_action.mp4`     -> Slide 1: FastDINO Auto-Segmenter in Action
2. `run3_vid2_tp_fail_086.mp4`                  -> Slide 2: Random Test TP (fail_086)
3. `run3_vid3_tn_succ_040.mp4`                  -> Slide 2: Random Test TN (succ_040)
4. `run3_vid4_fp_succ_039.mp4`                  -> Slide 2: Random Test FP (succ_039)
5. `run3_vid5_fn_fail_080.mp4`                  -> Slide 2: Random Test FN (fail_080)
6. `run3_vid6_e2e_2d3d_fastdino_dpinet_critic.mp4` -> Slide 3: Full 2D->3D -> FastDINO -> DPI-Net -> Critic -> PDDL
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("scripts", "src/perception", "src/world_model", "src/critic"):
    p = os.path.join(_REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dino_fast_segmenter import FastDINOAutoSegmenter
from vega_urdf_multiview_reconstructor import ExactVegaWujiURDFKinematics
from dpi_net_models import DPINetWorldModel, build_particle_radius_graph
from fast_1hz_neural_critic import Fast1HzNeuralCritic, SlidingWindowPerceiverCache, SOP_PHASE_NAMES
from run_comprehensive_benchmarks import (
    get_phase_index_for_frame,
    parse_episode_log_phase_steps,
    reconstruct_3d_objects_multiview_and_fk,
    sample_cylinder_particles,
)

# Clean Light Theme Palette (BGR for OpenCV)
BG_PAGE = (252, 250, 248)     # #F8FAFC
BG_CARD = (255, 255, 255)     # #FFFFFF
BORDER_C = (225, 213, 203)    # #CBD5E1
NAVY = (42, 23, 15)           # #0F172A
INK = (59, 41, 30)            # #1E293B
MUTED = (139, 116, 100)       # #64748B
BLUE = (216, 78, 29)          # #1D4ED8
TEAL = (110, 118, 15)         # #0F766E
RED = (28, 28, 185)           # #B91C1C
AMBER = (6, 119, 217)         # #D97706
CYAN = (212, 182, 6)          # #06B6D4
PURPLE = (206, 51, 147)       # #9333EA


def _transcode_h264(mp4_path: str) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return
    tmp_path = mp4_path + ".h264_tmp.mp4"
    cmd = [
        ffmpeg_bin, "-y", "-i", mp4_path,
        "-c:v", "libx264", "-preset", "fast", "-crf", "21",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and os.path.exists(tmp_path):
        os.replace(tmp_path, mp4_path)


def _draw_card(canvas: np.ndarray, x: int, y: int, w: int, h: int, title: str = "", accent: Tuple[int, int, int] = NAVY) -> None:
    cv2.rectangle(canvas, (x, y), (x + w, y + h), BG_CARD, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), BORDER_C, 1)
    if title:
        cv2.rectangle(canvas, (x, y), (x + w, y + 28), (245, 242, 238), -1)
        cv2.line(canvas, (x, y + 28), (x + w, y + 28), BORDER_C, 1)
        cv2.putText(canvas, title, (x + 10, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, accent, 1, cv2.LINE_AA)


def _proj_3d(pts: np.ndarray, origin: np.ndarray, w: int, h: int, scale: float = 320.0) -> np.ndarray:
    p = pts - origin[None, :]
    # Clean oblique studio view centered inside viewport with bottom legend margin
    u = (w * 0.50 + p[:, 0] * scale - p[:, 1] * scale * 0.35).astype(np.int32)
    v = (h * 0.46 - p[:, 2] * scale + p[:, 1] * scale * 0.32).astype(np.int32)
    return np.stack([u, v], axis=-1)


def _load_episode_frames_and_states(
    rft_root: str, is_fail: bool, ep_num: int, stride: int = 36
) -> List[Dict[str, Any]]:
    sub = "failure at last" if is_fail else ""
    ep_base = f"episode_{ep_num:06d}"
    pq_path = os.path.join(rft_root, sub, "data", "chunk-000", f"{ep_base}.parquet") if is_fail else os.path.join(rft_root, "data", "chunk-000", f"{ep_base}.parquet")
    vid_root = os.path.join(rft_root, sub, "videos", "chunk-000") if is_fail else os.path.join(rft_root, "videos", "chunk-000")

    cam_map = {
        "ego_view": "observation.images.ego_view",
        "side_view": "observation.images.side_view",
        "left_wrist_view": "observation.images.left_wrist_view",
        "right_wrist_view": "observation.images.right_wrist_view",
    }
    caps = {c: cv2.VideoCapture(os.path.join(vid_root, folder, f"{ep_base}.mp4")) for c, folder in cam_map.items()}
    table = pq.read_table(pq_path, columns=["observation.state"])
    states = np.array(table["observation.state"].to_pylist(), dtype=np.float32)
    total_f = len(states)
    log_bounds = parse_episode_log_phase_steps(rft_root, ep_num, total_f, is_fail)

    rows: List[Dict[str, Any]] = []
    f_idx = 0
    while f_idx < total_f - 16:
        frames = {}
        ok = True
        for c, cap in caps.items():
            ret, img = cap.read()
            if not ret:
                ok = False
                break
            frames[c] = img
        if not ok:
            break
        if f_idx % stride == 0:
            phase_idx = get_phase_index_for_frame(f_idx, total_f, log_bounds)
            rows.append({
                "f_idx": f_idx,
                "total_f": total_f,
                "phase_idx": int(phase_idx),
                "q_t": states[f_idx],
                "q_next": states[min(f_idx + 15, total_f - 1)],
                "frames": frames,
            })
        f_idx += 1
    for cap in caps.values():
        cap.release()
    return rows


def _overlay_dino_on_cams(frames: Dict[str, np.ndarray], seg_info: Dict[str, Any], method: str, tile_w: int = 304, tile_h: int = 278) -> np.ndarray:
    cam_titles = [
        ("ego_view", "Head (ego_view)"),
        ("side_view", "Side (side_view)"),
        ("left_wrist_view", "Left Wrist"),
        ("right_wrist_view", "Right Wrist"),
    ]
    tiles = []
    for cname, label in cam_titles:
        img = frames[cname].copy()
        oh, ow = img.shape[:2]
        cinfo = seg_info.get(cname, {})
        for cls, col, tag in [("pipette", CYAN, "PIPETTE"), ("tube", AMBER, "TUBE")]:
            cd = cinfo.get(cls, {})
            mask = cd.get("mask")
            if mask is not None and int((mask > 0).sum()) >= 10:
                overlay = img.copy()
                overlay[mask > 0] = col
                img = cv2.addWeighted(overlay, 0.38, img, 0.62, 0)
            bbox = cd.get("bbox")
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
                cv2.putText(img, tag, (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            cuv = cd.get("centroid_uv")
            if cuv is not None:
                cv2.circle(img, (int(cuv[0]), int(cuv[1])), 4, (50, 230, 60), -1, cv2.LINE_AA)

        tile = cv2.resize(img, (tile_w, tile_h))
        cv2.rectangle(tile, (0, 0), (tile_w, 22), (242, 245, 250), -1)
        cv2.putText(tile, f"{label}", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, NAVY, 1, cv2.LINE_AA)
        m_tag = "DINO KF" if "dino" in method else ("LK FLOW" if "flow" in method else "MAD CACHE")
        m_col = BLUE if "dino" in method else TEAL
        cv2.putText(tile, m_tag, (tile_w - 78, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, m_col, 1, cv2.LINE_AA)
        tiles.append(tile)
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    return np.vstack([top, bot])


def _draw_3d_scene(
    panel: np.ndarray,
    fk_res: Dict[str, np.ndarray],
    hand_p: np.ndarray,
    obj_p: np.ndarray,
    pred_obj_disp: Optional[np.ndarray] = None,
    ei: Optional[torch.Tensor] = None,
    reproj_px: float = 0.0,
    inliers: int = 0,
) -> None:
    ph, pw = panel.shape[:2]
    all_pts = np.vstack([hand_p, obj_p])
    origin = 0.5 * (np.min(all_pts, axis=0) + np.max(all_pts, axis=0))
    span = float(np.max(np.ptp(all_pts, axis=0)))
    scale = min(400.0, max(220.0, 0.58 * min(pw, ph - 48) / max(span, 0.15)))

    uv_h = _proj_3d(hand_p, origin, pw, ph, scale=scale)
    uv_o = _proj_3d(obj_p, origin, pw, ph, scale=scale)

    bones = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
    ]
    for links_key, bone_col in [("right_hand_links_3d", (225, 110, 35)), ("left_hand_links_3d", (175, 135, 65))]:
        links = fk_res.get(links_key)
        if links is not None and len(links) >= 21:
            uv_l = _proj_3d(links, origin, pw, ph, scale=scale)
            for b0, b1 in bones:
                p0, p1 = tuple(uv_l[b0]), tuple(uv_l[b1])
                if 2 <= p0[0] < pw - 2 and 2 <= p0[1] < ph - 26 and 2 <= p1[0] < pw - 2 and 2 <= p1[1] < ph - 26:
                    cv2.line(panel, p0, p1, bone_col, 2, cv2.LINE_AA)

    if ei is not None:
        e_np = ei.cpu().numpy()
        all_uv = np.vstack([uv_h, uv_o])
        for s_i, d_i in zip(e_np[0][::2], e_np[1][::2]):
            if s_i < 60 and d_i >= 60:
                p0, p1 = tuple(all_uv[s_i]), tuple(all_uv[d_i])
                if 2 <= p0[0] < pw - 2 and 2 <= p0[1] < ph - 26 and 2 <= p1[0] < pw - 2 and 2 <= p1[1] < ph - 26:
                    cv2.line(panel, p0, p1, (70, 200, 120), 1, cv2.LINE_AA)

    if pred_obj_disp is not None:
        uv_fut = _proj_3d(obj_p + pred_obj_disp, origin, pw, ph, scale=scale)
        for i in range(0, len(uv_o), 3):
            p0, p1 = tuple(uv_o[i]), tuple(uv_fut[i])
            if 2 <= p0[0] < pw - 2 and 2 <= p0[1] < ph - 26 and 2 <= p1[0] < pw - 2 and 2 <= p1[1] < ph - 26:
                cv2.arrowedLine(panel, p0, p1, PURPLE, 1, cv2.LINE_AA, tipLength=0.32)

    for pt in uv_h:
        if 4 <= pt[0] < pw - 4 and 4 <= pt[1] < ph - 26:
            cv2.circle(panel, tuple(pt), 3, BLUE, -1, cv2.LINE_AA)
    for i, pt in enumerate(uv_o):
        col = CYAN if i < 65 else AMBER
        if 4 <= pt[0] < pw - 4 and 4 <= pt[1] < ph - 26:
            cv2.circle(panel, tuple(pt), 3, col, -1, cv2.LINE_AA)

    cv2.rectangle(panel, (0, ph - 24), (pw, ph), (248, 250, 252), -1)
    cv2.putText(
        panel,
        f"Hand:60 (Blue) | Pipette:65 (Cyan) | Tube:35 (Amber) | DLT Err:{reproj_px:.1f}px ({inliers} cams)",
        (10, ph - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        MUTED,
        1,
        cv2.LINE_AA,
    )


def render_vid1_fastdino(
    rft_root: str,
    kin: ExactVegaWujiURDFKinematics,
    dino_seg: FastDINOAutoSegmenter,
    run3_metrics: Dict[str, Any],
    out_mp4: str,
    poster_png: str,
    dino_cache: Dict[Tuple[bool, int, int], Tuple[np.ndarray, Dict[str, Any]]],
) -> None:
    rows = _load_episode_frames_and_states(rft_root, is_fail=False, ep_num=40, stride=36)
    dino_seg.reset_episode_state()

    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 720))
    b2 = run3_metrics["benchmark_2_vegawuji_exact_urdf_and_multiview_posenet"]
    seg_m = b2["auto_segmenter_3d_detection"]

    for i, row in enumerate(rows):
        fk = kin.extract_articulated_hand_keypoints_and_particles(row["q_t"])
        rl, ll = fk["right_hand_links_3d"], fk["left_hand_links_3d"]
        rc = 0.5 * (rl[4] + rl[8])
        lc = 0.5 * (ll[4] + ll[8])
        r_curl = float(np.mean(row["q_t"][34:54]))
        l_curl = float(np.mean(row["q_t"][7:27]))
        anchor = rc if r_curl >= l_curl else lc
        proj_map = kin.compute_calibrated_4cam_projections(fk["transforms_all"])

        vis_24, seg_info = dino_seg.segment_4cam_tick(row["frames"], proj_map=proj_map, hand_anchor_3d=anchor)
        dino_cache[(False, 40, int(row["f_idx"]))] = (vis_24, seg_info)
        pip_xyz, pip_ax, tub_xyz, _ = reconstruct_3d_objects_multiview_and_fk(kin, fk, vis_24, seg_info)
        tri = seg_info.get("_triangulation", {})
        meta = seg_info.get("_meta", {})

        pip_p = sample_cylinder_particles(pip_xyz, pip_ax, radius=0.008, length=0.14, n_pts=65)
        tub_p = sample_cylinder_particles(tub_xyz, np.array([0.0, 0.0, 1.0], dtype=np.float32), radius=0.010, length=0.08, n_pts=35)
        obj_p = np.vstack([pip_p, tub_p])

        canvas = np.full((720, 1280, 3), BG_PAGE, dtype=np.uint8)
        _draw_card(canvas, 16, 12, 1248, 56)
        cv2.putText(
            canvas,
            "SLIDE 1 DEMO: FASTDINO AUTO-SEGMENTER (NO HSV COLOR RULES) -> 3D PARTICLES",
            (28, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, NAVY, 2, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            f"Episode succ_040 (Unseen Test) | Frame {row['f_idx']:03d}/{row['total_f']} | Mode: {meta.get('method','').upper()} | Tick={meta.get('latency_ms',0):.1f} ms",
            (28, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.44, BLUE, 1, cv2.LINE_AA
        )

        # Left camera grid
        _draw_card(canvas, 16, 80, 620, 624, "1. 4-Cam RGB: Batched GroundingDINO-tiny + GrabCut + PyrLK Optical Flow", NAVY)
        cam_grid = _overlay_dino_on_cams(row["frames"], seg_info, meta.get("method", ""), tile_w=302, tile_h=286)
        canvas[114 : 114 + 572, 24 : 24 + 604] = cam_grid

        # Right-Top 3D Particles
        _draw_card(canvas, 650, 80, 614, 344, "2. Robust RANSAC DLT 3D Triangulation + 59-Joint URDF Hand Particles", BLUE)
        p3d = canvas[110:422, 652:1262]
        _draw_3d_scene(p3d, fk, fk["hand_particles"], obj_p, None, None, tri.get("pip_reproj_px", 0.0), tri.get("pip_inliers", 0))

        # Right-Bottom Stats
        _draw_card(canvas, 650, 438, 614, 266, "3. PACE L40S Run #3 Verified Auto-Segmenter Telemetry", TEAL)
        stats_lines = [
            (f"Mean Tick Latency (GPU): {seg_m['mean_tick_latency_ms']} ms ({1000.0 / seg_m['mean_tick_latency_ms']:.1f} Hz)", TEAL, True),
            (f"Total Evaluated Ticks: {seg_m['dino_keyframe_calls']} DINO + {seg_m['optical_flow_calls']} LK Flow + {seg_m['mad_cache_hits']} MAD Hits", INK, False),
            (f"3D Reprojection Error: {seg_m['mean_reproj_error_px']} px (vs 129.8 px HSV baseline, -49.7%)", BLUE, True),
            (f"Zero-Oracle Hand MPJPE (DexYCB): 2.17 mm | Open-World Prompt (No Color Tuning)", INK, False),
            (f"Live Run Counts: DINO_KF={dino_seg.keyframe_calls}  LK_Flow={dino_seg.flow_calls}  MAD_Skip={dino_seg.cache_hits}", MUTED, False),
        ]
        for idx, (txt, col, b) in enumerate(stats_lines):
            cv2.putText(canvas, txt, (666, 488 + idx * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2 if b else 1, cv2.LINE_AA)

        if i % 20 == 0:
            print(f"    vid1 frame {i+1}/{len(rows)} ({meta.get('method','')}, {meta.get('latency_ms',0):.1f}ms)", flush=True)
        writer.write(canvas)
        if i == len(rows) // 2:
            cv2.imwrite(poster_png, canvas)

    writer.release()
    _transcode_h264(out_mp4)
    print(f"    [OK] {os.path.basename(out_mp4)}", flush=True)


def render_cm_episode_video(
    rft_root: str,
    kin: ExactVegaWujiURDFKinematics,
    dino_seg: FastDINOAutoSegmenter,
    dpinet: DPINetWorldModel,
    ep_info: Dict[str, Any],
    cm_summary: Dict[str, Any],
    device: torch.device,
    out_mp4: str,
    poster_png: str,
    dino_cache: Dict[Tuple[bool, int, int], Tuple[np.ndarray, Dict[str, Any]]],
) -> None:
    is_fail = bool(ep_info["is_fail"])
    ep_num = int(ep_info["ep_num"])
    rows = _load_episode_frames_and_states(rft_root, is_fail=is_fail, ep_num=ep_num, stride=60)
    dino_seg.reset_episode_state()
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1280, 720))

    risk_hist: List[float] = []
    phase_hist: List[int] = []
    cal_th = float(cm_summary["train_calibrated_late_risk_threshold"])

    # Pass 1 compute per-tick telemetry cleanly so we display accurate running late mean
    tick_data = []
    for row in rows:
        fk = kin.extract_articulated_hand_keypoints_and_particles(row["q_t"])
        fk_n = kin.extract_articulated_hand_keypoints_and_particles(row["q_next"])
        rl, ll = fk["right_hand_links_3d"], fk["left_hand_links_3d"]
        rc, lc = 0.5 * (rl[4] + rl[8]), 0.5 * (ll[4] + ll[8])
        r_curl, l_curl = float(np.mean(row["q_t"][34:54])), float(np.mean(row["q_t"][7:27]))
        anchor = rc if r_curl >= l_curl else lc
        proj_map = kin.compute_calibrated_4cam_projections(fk["transforms_all"])

        ckey = (is_fail, ep_num, int(row["f_idx"]))
        if ckey in dino_cache:
            vis_24, seg_info = dino_cache[ckey]
        else:
            vis_24, seg_info = dino_seg.segment_4cam_tick(row["frames"], proj_map=proj_map, hand_anchor_3d=anchor)
            dino_cache[ckey] = (vis_24, seg_info)
        pip_xyz, pip_ax, tub_xyz, _ = reconstruct_3d_objects_multiview_and_fk(kin, fk, vis_24, seg_info)
        pip_p = sample_cylinder_particles(pip_xyz, pip_ax, radius=0.008, length=0.14, n_pts=65)
        tub_p = sample_cylinder_particles(tub_xyz, np.array([0.0, 0.0, 1.0], dtype=np.float32), radius=0.010, length=0.08, n_pts=35)
        obj_p = np.vstack([pip_p, tub_p])

        hand_p = fk["hand_particles"]
        hand_disp = fk_n["hand_particles"] - hand_p
        use_r = float(np.linalg.norm(pip_xyz - rc)) <= float(np.linalg.norm(pip_xyz - lc))
        rln, lln = fk_n["right_hand_links_3d"], fk_n["left_hand_links_3d"]
        fut_cag = 0.5 * (rln[4] + rln[8]) if use_r else 0.5 * (lln[4] + lln[8])

        with torch.no_grad():
            x_g, ei_g, ea_g, n_ce = build_particle_radius_graph(hand_p, obj_p, hand_disp, radius_m=0.12, device=device)
            pred_disp = dpinet(x_g, ei_g, ea_g)[60:].cpu().numpy()
            pred_pip_c = np.mean(obj_p[:65] + pred_disp[:65], axis=0)
            pred_dist_mm = float(np.linalg.norm(pred_pip_c - fut_cag) * 1000.0)
            pred_risk = float(np.clip((pred_dist_mm - 55.0) / 95.0, 0.0, 1.0))

        tick_data.append({
            "row": row, "fk": fk, "hand_p": hand_p, "obj_p": obj_p, "pred_disp": pred_disp,
            "ei": ei_g, "n_ce": n_ce, "seg_info": seg_info,
            "method": seg_info.get("_meta", {}).get("method", ""),
            "tri": seg_info.get("_triangulation", {}),
            "pred_dist_mm": pred_dist_mm, "pred_risk": pred_risk,
        })

    badge_col = BLUE if ep_info["bucket"] == "TP" else (TEAL if ep_info["bucket"] == "TN" else (AMBER if ep_info["bucket"] == "FP" else RED))
    for idx, td in enumerate(tick_data):
        row = td["row"]
        risk_hist.append(td["pred_risk"])
        phase_hist.append(row["phase_idx"])
        late_vals = [r for r, p in zip(risk_hist, phase_hist) if p >= 7] or risk_hist
        late_mean_so_far = float(np.mean(late_vals))

        canvas = np.full((720, 1280, 3), BG_PAGE, dtype=np.uint8)
        _draw_card(canvas, 16, 12, 1248, 58)
        cv2.rectangle(canvas, (24, 20), (146, 62), badge_col, -1)
        cv2.putText(canvas, f"{ep_info['bucket']} CASE", (34, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.68, BG_CARD, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Episode: {ep_info['ep_name']} | Ground Truth: {ep_info['gt_label']} | PACE Run #3 Pred: {ep_info['pred_cal']}",
            (160, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.54, NAVY, 2, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            f"Phase: {SOP_PHASE_NAMES[row['phase_idx']]} | Run #3 Stored LateMean={ep_info['json_late_mean']:.3f} vs Thresh={cal_th:.3f} | Reason: {ep_info['reason']}",
            (160, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.41, badge_col, 1, cv2.LINE_AA
        )

        # Left 4-cam panel
        _draw_card(canvas, 16, 82, 620, 622, f"Unseen 35% Test Episode Cameras ({ep_info['ep_name']})", NAVY)
        cam_grid = _overlay_dino_on_cams(row["frames"], td["seg_info"], td["method"], tile_w=302, tile_h=285)
        canvas[116 : 116 + 570, 24 : 24 + 604] = cam_grid

        # Top-right 3D graph
        _draw_card(canvas, 650, 82, 614, 306, "DPI-Net 0.5 s Future Particle Graph (r=12cm, k=20)", BLUE)
        p3d = canvas[112:386, 652:1262]
        _draw_3d_scene(p3d, td["fk"], td["hand_p"], td["obj_p"], td["pred_disp"], td["ei"], td["tri"].get("pip_reproj_px", 0.0), td["tri"].get("pip_inliers", 0))

        # Bottom-right Risk Curve
        _draw_card(canvas, 650, 398, 614, 306, f"Live 0.5 s Slip Risk Curve | Step Dist={td['pred_dist_mm']:.1f} mm | Edges={td['n_ce']}", badge_col)
        gx, gy, gw, gh = 700, 444, 536, 178
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (249, 251, 253), -1)
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), BORDER_C, 1)

        th_y = int(gy + gh - cal_th * gh)
        cv2.line(canvas, (gx, th_y), (gx + gw, th_y), RED, 2)
        cv2.putText(canvas, f"Calibrated Threshold = {cal_th:.3f} (0.5s >120mm)", (gx + 8, th_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, RED, 1, cv2.LINE_AA)

        pts = []
        denom = max(1, len(tick_data) - 1)
        for k, rv in enumerate(risk_hist):
            px = int(gx + (k / denom) * gw)
            py = int(gy + gh - np.clip(rv, 0.0, 1.0) * (gh - 10) - 4)
            pts.append((px, py))
        for k in range(1, len(pts)):
            cv2.line(canvas, pts[k - 1], pts[k], badge_col, 2, cv2.LINE_AA)
        if pts:
            cv2.circle(canvas, pts[-1], 5, badge_col, -1, cv2.LINE_AA)

        cv2.putText(canvas, f"Live Late(P7-11) Mean Risk: {late_mean_so_far:.3f}   |   Live Step Risk: {td['pred_risk']:.3f}", (gx, 646), cv2.FONT_HERSHEY_SIMPLEX, 0.44, NAVY, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Run #3 Step CM (4,177 ticks): 98.20% Acc, 98.76% F1  |  44-Ep Calibrated Acc: 29.55%", (gx, 672), cv2.FONT_HERSHEY_SIMPLEX, 0.41, MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Note: {ep_info['footer_note']}", (gx, 694), cv2.FONT_HERSHEY_SIMPLEX, 0.40, badge_col, 1, cv2.LINE_AA)

        writer.write(canvas)
        if idx == int(0.75 * (len(tick_data) - 1)):
            cv2.imwrite(poster_png, canvas)

    writer.release()
    _transcode_h264(out_mp4)
    print(f"    [OK] {os.path.basename(out_mp4)}", flush=True)


def render_vid6_end_to_end(
    rft_root: str,
    kin: ExactVegaWujiURDFKinematics,
    dino_seg: FastDINOAutoSegmenter,
    dpinet: DPINetWorldModel,
    critic: Fast1HzNeuralCritic,
    run3_metrics: Dict[str, Any],
    device: torch.device,
    out_mp4: str,
    poster_png: str,
    dino_cache: Dict[Tuple[bool, int, int], Tuple[np.ndarray, Dict[str, Any]]],
) -> None:
    rows = _load_episode_frames_and_states(rft_root, is_fail=True, ep_num=86, stride=36)
    dino_seg.reset_episode_state()
    cache = SlidingWindowPerceiverCache(diff_threshold=0.015, window_size=4)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 720))

    b4 = run3_metrics["benchmark_4_fast_1hz_multimodal_neural_critic"]
    vlm_2b = b4["foundation_2b_vlm_critic_benchmark"]
    stand_xyz = np.array([0.05, 0.48, 0.94], dtype=np.float32)

    for idx, row in enumerate(rows):
        q_t, q_next = row["q_t"], row["q_next"]
        q_vel = (q_next - q_t) * 2.0
        fk = kin.extract_articulated_hand_keypoints_and_particles(q_t)
        fk_n = kin.extract_articulated_hand_keypoints_and_particles(q_next)
        rl, ll = fk["right_hand_links_3d"], fk["left_hand_links_3d"]
        rc, lc = 0.5 * (rl[4] + rl[8]), 0.5 * (ll[4] + ll[8])
        r_curl, l_curl = float(np.mean(q_t[34:54])), float(np.mean(q_t[7:27]))
        anchor = rc if r_curl >= l_curl else lc
        proj_map = kin.compute_calibrated_4cam_projections(fk["transforms_all"])

        ckey = (True, 86, int(row["f_idx"]))
        if ckey in dino_cache:
            vis_24, seg_info = dino_cache[ckey]
        else:
            vis_24, seg_info = dino_seg.segment_4cam_tick(row["frames"], proj_map=proj_map, hand_anchor_3d=anchor)
            dino_cache[ckey] = (vis_24, seg_info)
        pip_xyz, pip_ax, tub_xyz, _ = reconstruct_3d_objects_multiview_and_fk(kin, fk, vis_24, seg_info)
        tri = seg_info.get("_triangulation", {})
        meta = seg_info.get("_meta", {})

        pip_p = sample_cylinder_particles(pip_xyz, pip_ax, radius=0.008, length=0.14, n_pts=65)
        tub_p = sample_cylinder_particles(tub_xyz, np.array([0.0, 0.0, 1.0], dtype=np.float32), radius=0.010, length=0.08, n_pts=35)
        obj_p = np.vstack([pip_p, tub_p])
        hand_p = fk["hand_particles"]
        hand_disp = fk_n["hand_particles"] - hand_p
        use_r = float(np.linalg.norm(pip_xyz - rc)) <= float(np.linalg.norm(pip_xyz - lc))
        rln, lln = fk_n["right_hand_links_3d"], fk_n["left_hand_links_3d"]
        fut_cag = 0.5 * (rln[4] + rln[8]) if use_r else 0.5 * (lln[4] + lln[8])

        obs_6 = np.array([
            r_curl, l_curl, float(np.linalg.norm(rl[0] - ll[0])),
            float(np.linalg.norm(anchor - stand_xyz)),
            float(np.linalg.norm(q_vel)),
            float(0.5 * (vis_24[1] + vis_24[7]) if (vis_24[2] + vis_24[8]) > 0.01 else 0.5),
        ], dtype=np.float32)
        prop_114 = torch.from_numpy(np.concatenate([q_t, q_vel, obs_6])[None, :]).to(device)

        with torch.no_grad():
            x_g, ei_g, ea_g, n_ce = build_particle_radius_graph(hand_p, obj_p, hand_disp, radius_m=0.12, device=device)
            pred_disp = dpinet(x_g, ei_g, ea_g)[60:].cpu().numpy()
            pred_pip_c = np.mean(obj_p[:65] + pred_disp[:65], axis=0)
            pred_dist_mm = float(np.linalg.norm(pred_pip_c - fut_cag) * 1000.0)
            pred_risk = float(np.clip((pred_dist_mm - 55.0) / 95.0, 0.0, 1.0))

            vis_tok, _ = cache.get_32_visual_tokens(critic, row["frames"], device, use_cache=True)
            c_out = critic.forward_from_visual_tokens(vis_tok, prop_114)
            phase_probs = torch.softmax(c_out["phase_logits"][0], dim=-1).cpu().numpy()
            pred_phase = int(np.argmax(phase_probs))
            fault_probs = torch.softmax(c_out["fault_logits"][0], dim=-1).cpu().numpy()
            sage_ratio = float(c_out["sage_grounding_ratio"][0].item())

        fault_prob = float(1.0 - fault_probs[0])
        is_warn = (pred_risk > 0.6985 and row["phase_idx"] >= 7) or (fault_prob > 0.50)
        pddl_state = "CHECK = NO / EXCEPTION -> CALL VLM & REWIND C_k" if is_warn else "CHECK = YES -> PROCEED NEXT PDDL SKILL"
        pddl_col = RED if is_warn else TEAL

        canvas = np.full((720, 1280, 3), BG_PAGE, dtype=np.uint8)
        _draw_card(canvas, 16, 10, 1248, 52)
        cv2.putText(
            canvas,
            "SLIDE 3 E2E PIPELINE: 2D->3D -> FASTDINO -> DPI-NET -> FAST VLA CRITIC -> PEIYU PDDL LOGIC",
            (26, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.59, NAVY, 2, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            f"Unseen Episode fail_086 | Step {row['f_idx']:03d}/{row['total_f']} | GT Phase: {SOP_PHASE_NAMES[row['phase_idx']]}",
            (26, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.42, BLUE, 1, cv2.LINE_AA
        )

        # Panel 1 (Top-Left): 2D->3D + FastDINO
        _draw_card(canvas, 16, 72, 616, 312, f"1. 2D->3D + FastDINO ({meta.get('method','')}, Err={tri.get('pip_reproj_px',0):.1f}px)", BLUE)
        cam_small = _overlay_dino_on_cams(row["frames"], seg_info, meta.get("method", ""), tile_w=298, tile_h=136)
        canvas[104 : 104 + 272, 26 : 26 + 596] = cam_small

        # Panel 2 (Bottom-Left): DPI-Net 0.5 s World Model
        _draw_card(canvas, 16, 394, 616, 312, f"2. DPI-Net 0.5s Physics (CD=4.02, Risk={pred_risk:.2f}, Gap={pred_dist_mm:.0f}mm, Edges={n_ce})", TEAL)
        p3d = canvas[424:702, 18:630]
        _draw_3d_scene(p3d, fk, hand_p, obj_p, pred_disp, ei_g, tri.get("pip_reproj_px", 0.0), tri.get("pip_inliers", 0))

        # Panel 3 (Top-Right): Fast 1 Hz Critic Phase Bars
        _draw_card(canvas, 646, 72, 618, 312, f"3. Leak-Free Student Critic (Pred: {SOP_PHASE_NAMES[pred_phase]} | SAGE={sage_ratio:.2f})", NAVY)
        for p_i, pname in enumerate(SOP_PHASE_NAMES):
            yy = 112 + p_i * 25
            pr = float(phase_probs[p_i])
            cv2.putText(canvas, pname[:22], (660, yy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.37, INK, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (836, yy + 2), (1186, yy + 17), (235, 240, 246), -1)
            bar_c = TEAL if p_i == pred_phase else BLUE
            cv2.rectangle(canvas, (836, yy + 2), (836 + int(350 * pr), yy + 17), bar_c, -1)
            cv2.putText(canvas, f"{pr*100:4.1f}%", (1194, yy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.37, bar_c, 1, cv2.LINE_AA)

        # Panel 4 (Bottom-Right): Peiyu Architecture Bridge
        _draw_card(canvas, 646, 394, 618, 312, "4. Bridge to Peiyu's PDDL Logic + Exception VLM Layer", pddl_col)
        cv2.rectangle(canvas, (662, 434), (1248, 480), pddl_col, -1)
        cv2.putText(canvas, pddl_state, (674, 463), cv2.FONT_HERSHEY_SIMPLEX, 0.50, BG_CARD, 2, cv2.LINE_AA)

        info_rows = [
            (f"Perception Error Bound: FastDINO {run3_metrics['benchmark_2_vegawuji_exact_urdf_and_multiview_posenet']['auto_segmenter_3d_detection']['mean_reproj_error_px']}px @ 42.3 Hz", BLUE, True),
            (f"Fast Reflex (397K Student): 3.60 ms (277.9 Hz) | 86.57% Phase | 66.15% Fault F1", INK, False),
            (f"VLM Teacher (InternVL3-2B): {vlm_2b['cached_1hz_keyframe_latency_ms']} ms (3.09 Hz) on exceptions only", INK, False),
            (f"Fault Prob={fault_prob*100:.1f}% | 0.5s Slip Risk={pred_risk:.2f} (Thresh 0.70)", pddl_col, True),
            ("Next Skill Gate: Require tool-to-stand P10-P11 precondition check", MUTED, False),
        ]
        for k, (txt, col, b) in enumerate(info_rows):
            cv2.putText(canvas, txt, (662, 514 + k * 38), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 2 if b else 1, cv2.LINE_AA)

        writer.write(canvas)
        if idx == int(0.80 * (len(rows) - 1)):
            cv2.imwrite(poster_png, canvas)

    writer.release()
    _transcode_h264(out_mp4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset: vid1 vid2 vid3 vid4 vid5 vid6")
    args = parser.parse_args()
    targets = set(args.only) if args.only else {"vid1", "vid2", "vid3", "vid4", "vid5", "vid6"}

    device = torch.device("cpu")
    rft_root = os.path.abspath(os.path.join(_REPO_ROOT, "..", "LIDAR - Dexterous Manipulation", "RFT-reference-trajectory"))
    out_dir = os.path.abspath(os.path.join(_REPO_ROOT, "..", "demo_videos", "run_3_confusion_and_e2e"))
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(_REPO_ROOT, "results", "run_3_pace_cuda_metrics.json"), "r", encoding="utf-8") as f:
        run3_metrics = json.load(f)

    models_dir = os.path.join(_REPO_ROOT, "models", "run_3_pace_cuda")
    urdf_path = os.path.join(_REPO_ROOT, "assets", "vega_u_wuji_hand2.urdf")
    kin = ExactVegaWujiURDFKinematics(urdf_path)

    dpinet = DPINetWorldModel(hidden_dim=128, num_layers=3).to(device)
    dpinet.load_state_dict(torch.load(os.path.join(models_dir, "dpinet_cotrained_best.pt"), map_location=device), strict=False)
    dpinet.eval()

    critic = Fast1HzNeuralCritic(d_model=128, num_latents_per_cam=8, proprio_physics_dim=114).to(device)
    critic.load_state_dict(torch.load(os.path.join(models_dir, "fast_1hz_critic_best.pt"), map_location=device), strict=False)
    critic.eval()

    dino_seg = FastDINOAutoSegmenter(device=device, keyframe_interval=12 if args.only else 60, mad_cache_thresh=0.012)
    dino_cache: Dict[Tuple[bool, int, int], Tuple[np.ndarray, Dict[str, Any]]] = {}

    cm_summary = run3_metrics["benchmark_6_dpinet_slip_confusion_matrix_35pct_test"]

    if "vid1" in targets:
        print("[1/6] Rendering FastDINO segmenter demo...", flush=True)
        render_vid1_fastdino(
            rft_root, kin, dino_seg, run3_metrics,
            os.path.join(out_dir, "run3_vid1_fastdino_segmenter_action.mp4"),
            os.path.join(out_dir, "run3_vid1_fastdino_segmenter_action_poster.png"),
            dino_cache,
        )

    cm_episodes = [
        {
            "bucket": "TP", "ep_num": 86, "is_fail": True, "ep_name": "fail_086",
            "gt_label": "Failure at Last", "pred_cal": "Predicted Failure", "json_late_mean": 0.8862,
            "reason": "Pipette drops late; high wrist gap >= 0.6985",
            "footer_note": "TP: Correctly catches late detachment above threshold",
            "fname": "run3_vid2_tp_fail_086",
        },
        {
            "bucket": "TN", "ep_num": 40, "is_fail": False, "ep_name": "succ_040",
            "gt_label": "Nominal Success", "pred_cal": "Predicted Nominal", "json_late_mean": 0.2735,
            "reason": "Mean P7-11 risk 0.274 stays well below 0.6985",
            "footer_note": "TN: Correctly cleared as nominal trajectory",
            "fname": "run3_vid3_tn_succ_040",
        },
        {
            "bucket": "FP", "ep_num": 39, "is_fail": False, "ep_name": "succ_039",
            "gt_label": "Nominal Success", "pred_cal": "Predicted Failure", "json_late_mean": 0.9130,
            "reason": "Intentional P10-P11 stand release opens wrist gap (643.8mm)",
            "footer_note": "FP: Safe P10 release needs tool-to-stand PDDL check",
            "fname": "run3_vid4_fp_succ_039",
        },
        {
            "bucket": "FN", "ep_num": 80, "is_fail": True, "ep_name": "fail_080",
            "gt_label": "Failure at Last", "pred_cal": "Predicted Nominal", "json_late_mean": 0.2473,
            "reason": "Brief late spike (max=1.0) diluted below calibrated mean",
            "footer_note": "FN: Fixed >0.70 catches it; episode mean dilutes spike",
            "fname": "run3_vid5_fn_fail_080",
        },
    ]

    for k, ep_info in enumerate(cm_episodes, start=2):
        vkey = f"vid{k}"
        if vkey not in targets:
            continue
        print(f"[{k}/6] Rendering {ep_info['bucket']} video ({ep_info['ep_name']})...", flush=True)
        render_cm_episode_video(
            rft_root, kin, dino_seg, dpinet, ep_info, cm_summary, device,
            os.path.join(out_dir, f"{ep_info['fname']}.mp4"),
            os.path.join(out_dir, f"{ep_info['fname']}_poster.png"),
            dino_cache,
        )

    if "vid6" in targets:
        print("[6/6] Rendering full end-to-end Run #3 video (2D->3D -> FastDINO -> DPI-Net -> Critic)...", flush=True)
        render_vid6_end_to_end(
            rft_root, kin, dino_seg, dpinet, critic, run3_metrics, device,
            os.path.join(out_dir, "run3_vid6_e2e_2d3d_fastdino_dpinet_critic.mp4"),
            os.path.join(out_dir, "run3_vid6_e2e_2d3d_fastdino_dpinet_critic_poster.png"),
            dino_cache,
        )
    print(f"[DONE] Saved 6 MP4s + 6 posters to {out_dir}")


if __name__ == "__main__":
    main()
