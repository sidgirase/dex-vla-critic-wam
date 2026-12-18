#!/usr/bin/env python3
"""
Render Side-by-Side 2x3 Particle & Mask Comparison Video on DexYCB (Stage A)
===========================================================================
Compares Oracle GT (`S0_oracle`) alongside all 5 perception ablations:
`S3_det_cutie`, `S5_gdino_sam2`, `S1_hsv`, `S4_det_sam2tiny`, `S2_yolo_seg`.
Each tile displays:
- Left: Camera 0 RGB with semi-transparent predicted 2D object cutout
- Right: 3D particle cloud view (Gold = GT mesh particles, Cyan = Predicted 3D visual hull)
- Live badges: 3D Center Error (mm), Wrong-Object Swap warning, Speed (Hz)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("src", "src/perception", "src/world_model", "src/utils", "scripts"):
    p = os.path.join(_REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dexycb_multiview_loader import (
    DexYCBMultiViewReconstructor,
    YCB_CLASSES,
    farthest_point_sampling,
    parse_dexycb_extrinsics,
    parse_meta_yml,
)
from segmenter_suite import MultiMethodSegmenter
from run_stage_a_dexycb import _build_or_load_split, _has_multiview_rgb, _mask_metrics


METHODS: List[Tuple[str, str, Tuple[int, int, int]]] = [
    ("S0_oracle", "Oracle (Human GT)", (100, 220, 130)),
    ("S3_det_cutie", "#1 Det + Cutie (1.1 Hz)", (250, 200, 60)),
    ("S5_gdino_sam2", "#2 GDINO + SAM2 (0.3 Hz)", (240, 160, 220)),
    ("S1_hsv", "Color HSV (48.6 Hz)", (90, 190, 255)),
    ("S4_det_sam2tiny", "Det + SAM2-Tiny (0.3 Hz)", (110, 140, 255)),
    ("S2_yolo_seg", "Zero-Shot YOLO-Seg (0.3 Hz)", (100, 100, 250)),
]


def _draw_particle_panel(
    w: int,
    h: int,
    gt_pts: np.ndarray,
    pred_pts: np.ndarray,
    hand_pts: np.ndarray | None,
    yaw_rad: float,
) -> np.ndarray:
    """Renders an orthographic rotating 3D scatter view of GT (gold) vs Predicted (cyan) particles."""
    panel = np.full((h, w, 3), (18, 25, 42), dtype=np.uint8)
    center = np.mean(gt_pts, axis=0)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    def _proj(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = (pts - center) @ R.T
        scale = min(w, h) * 3.1
        u = np.clip((w * 0.5 + rel[:, 0] * scale).astype(int), 2, w - 3)
        v = np.clip((h * 0.55 - (rel[:, 2] * 0.85 + rel[:, 1] * 0.35) * scale).astype(int), 2, h - 3)
        return u, v

    # Subtle floor crosshair
    cv2.line(panel, (12, h // 2), (w - 12, h // 2), (38, 52, 78), 1)
    cv2.line(panel, (w // 2, 24), (w // 2, h - 12), (38, 52, 78), 1)

    if hand_pts is not None and len(hand_pts) > 0:
        hu, hv = _proj(hand_pts)
        for x, y in zip(hu, hv):
            cv2.circle(panel, (int(x), int(y)), 2, (120, 130, 150), -1)

    gu, gv = _proj(gt_pts)
    for x, y in zip(gu, gv):
        cv2.circle(panel, (int(x), int(y)), 2, (60, 195, 255), -1)  # Gold in BGR

    if pred_pts is not None and len(pred_pts) > 0:
        pu, pv = _proj(pred_pts)
        for x, y in zip(pu, pv):
            cv2.circle(panel, (int(x), int(y)), 2, (255, 210, 60), -1)  # Cyan in BGR

    cv2.putText(panel, "3D Particles (Gold=GT, Cyan=Pred)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 215, 235), 1, cv2.LINE_AA)
    return panel


def _transcode_h264(mp4_path: str) -> None:
    tmp = mp4_path.replace(".mp4", "_tmp.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.replace(tmp, mp4_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2x3 Stage-A DexYCB Perception Ablation Comparison Video")
    parser.add_argument("--dex_root", type=str, default=os.path.join(os.path.expanduser("~"), "scratch", "capstone_datasets", "dexycb"))
    parser.add_argument("--split_path", type=str, default="runs/split_dexycb_65_35.json")
    parser.add_argument("--seq_idx", type=int, default=0)
    parser.add_argument("--max_frames", type=int, default=60)
    parser.add_argument("--frame_stride", type=int, default=2)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--out_mp4", type=str, default="demo_videos/run4_dexycb_5ablation_comparison.mp4")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    recon = DexYCBMultiViewReconstructor(args.dex_root, num_hand_particles=60, num_obj_particles=100)
    split = _build_or_load_split(args.dex_root, args.split_path, train_frac=0.65)
    test_names = set(split["test_sequences"])
    all_seqs = [d for d in sorted(glob.glob(os.path.join(recon.subj_dir, "2020*"))) if _has_multiview_rgb(d, min_cams=4)]
    test_seqs = [d for d in all_seqs if os.path.basename(d) in test_names] or all_seqs
    seq_dir = test_seqs[min(args.seq_idx, len(test_seqs) - 1)]

    meta = parse_meta_yml(os.path.join(seq_dir, "meta.yml"))
    ext_path = os.path.join(recon.calib_dir, f"extrinsics_{meta['extrinsics_id']}", "extrinsics.yml")
    extrinsics = parse_dexycb_extrinsics(ext_path)
    cam4 = [
        s for s in meta["serials"]
        if s in extrinsics and s in recon.intrinsics_cache
        and glob.glob(os.path.join(seq_dir, s, "color_*.jpg"))
        and glob.glob(os.path.join(seq_dir, s, "labels_*.npz"))
    ][:4]
    proj4 = {s: recon.intrinsics_cache[s] @ np.linalg.inv(extrinsics[s]).astype(np.float32)[:3, :4] for s in cam4}

    target_id = meta["target_ycb_id"]
    ycb_name = YCB_CLASSES.get(target_id, "object").split("_", 1)[-1].replace("_", " ")
    prompt_text = f"{ycb_name} . bottle . box . can . mug . bowl ."
    canon_fps = farthest_point_sampling(recon.ycb_model_points[target_id], 100)

    # Load frames once so all 6 methods run on identical imagery
    frame_items: List[Dict[str, Any]] = []
    num_f = min(meta["num_frames"], args.max_frames)
    for f_idx in range(0, num_f, args.frame_stride):
        frames4, gt_masks4 = {}, {}
        gt_obj_world, hand_pts = None, None
        ok = True
        for s in cam4:
            cp = os.path.join(seq_dir, s, f"color_{f_idx:06d}.jpg")
            lp = os.path.join(seq_dir, s, f"labels_{f_idx:06d}.npz")
            if not (os.path.exists(cp) and os.path.exists(lp)):
                ok = False
                break
            frames4[s] = cv2.imread(cp)
            lbl = np.load(lp)
            gt_masks4[s] = (lbl["seg"] == target_id).astype(np.uint8)
            pose_y = lbl["pose_y"][meta["grasp_ind"]]
            j3d = lbl["joint_3d"][0]
            if gt_obj_world is None and not np.allclose(pose_y, 0.0):
                T_c2w = extrinsics[s]
                oc = (pose_y[:, :3] @ canon_fps.T + pose_y[:, 3:4]).T
                oh = np.hstack([oc, np.ones((len(oc), 1), dtype=np.float32)])
                gt_obj_world = (T_c2w @ oh.T).T[:, :3].astype(np.float32)
            if hand_pts is None and np.all(j3d > -0.9):
                T_c2w = extrinsics[s]
                jh = np.hstack([j3d, np.ones((21, 1), dtype=np.float32)])
                j3w = (T_c2w @ jh.T).T[:, :3].astype(np.float32)
                hand_pts = recon.densify_hand_joints_to_particles(j3w)
        if ok and gt_obj_world is not None:
            frame_items.append({
                "f_idx": f_idx,
                "frames4": frames4,
                "gt_masks4": gt_masks4,
                "gt_obj_world": gt_obj_world,
                "hand_pts": hand_pts,
            })

    # Run each method sequentially to keep VRAM < 6 GB
    results_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for m_key, _, _ in METHODS:
        print(f"[Render] Running {m_key} on {len(frame_items)} frames of {os.path.basename(seq_dir)}...", flush=True)
        seg = MultiMethodSegmenter(method=m_key, device=device, use_cross_view=(m_key != "S1_hsv"), keyframe_interval=15)
        seg.reset_sequence()
        seq_res = []
        for item in frame_items:
            res = seg.segment_tick(
                item["frames4"],
                proj_map=proj4,
                prompt_text=prompt_text,
                hand_anchor_xyz=(np.mean(item["hand_pts"], axis=0) if item["hand_pts"] is not None else None),
                oracle_masks=item["gt_masks4"],
                hsv_preset="dexycb",
                norm_coords=False,
            )
            pred_masks_bin = {s: (res["per_cam"][s]["mask"] > 0).astype(np.uint8) for s in cam4}
            pred_obj = recon.visual_hull_space_carving(pred_masks_bin, proj4, volume_center=None, grid_res=20)
            c_err_mm = float(np.linalg.norm(np.mean(pred_obj, axis=0) - np.mean(item["gt_obj_world"], axis=0)) * 1000.0)
            iou0, _, sw0 = _mask_metrics(pred_masks_bin[cam4[0]], item["gt_masks4"][cam4[0]])
            seq_res.append({
                "mask0": pred_masks_bin[cam4[0]],
                "pred_obj": pred_obj,
                "err_mm": c_err_mm,
                "iou": iou0,
                "swap": sw0 > 0.5,
            })
        results_by_method[m_key] = seq_res
        del seg
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_mp4)), exist_ok=True)
    W, H = 1280, 720
    header_h = 52
    tile_w, tile_h = W // 3, (H - header_h) // 2
    writer = cv2.VideoWriter(args.out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))

    cam0 = cam4[0]
    for i, item in enumerate(frame_items):
        canvas = np.full((H, W, 3), (11, 19, 36), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (W, header_h), (16, 28, 52), -1)
        cv2.putText(
            canvas,
            f"DexYCB 2D->3D Perception Ablation | Target: {ycb_name} | Seq: {os.path.basename(seq_dir)} | Frame {item['f_idx']}",
            (18, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (248, 250, 252),
            2,
            cv2.LINE_AA,
        )

        img0 = item["frames4"][cam0]
        yaw = 0.08 * i
        for idx_m, (m_key, label, accent) in enumerate(METHODS):
            r_idx, c_idx = divmod(idx_m, 3)
            x0, y0 = c_idx * tile_w, header_h + r_idx * tile_h
            rec = results_by_method[m_key][i]

            # Left half: Cam 0 with mask overlay
            left_w, body_h = tile_w // 2 - 4, tile_h - 46
            vis_rgb = img0.copy()
            m0 = rec["mask0"] > 0
            overlay = vis_rgb.copy()
            overlay[m0] = accent
            vis_rgb = cv2.addWeighted(vis_rgb, 0.55, overlay, 0.45, 0)
            vis_rgb = cv2.resize(vis_rgb, (left_w, body_h))

            # Right half: 3D Particle comparison
            right_w = tile_w - left_w - 8
            p_panel = _draw_particle_panel(right_w, body_h, item["gt_obj_world"], rec["pred_obj"], item["hand_pts"], yaw)

            # Tile frame & labels
            cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + tile_w - 2, y0 + tile_h - 2), accent, 1)
            cv2.putText(canvas, label, (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, accent, 1, cv2.LINE_AA)
            status_txt = f"3D Err: {rec['err_mm']:.1f} mm | IoU: {rec['iou']*100:.0f}%"
            status_col = (100, 220, 130) if rec["err_mm"] < 25.0 else (90, 120, 255)
            if rec["swap"]:
                status_txt += " [WRONG OBJ]"
                status_col = (80, 90, 255)
            cv2.putText(canvas, status_txt, (x0 + 8, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_col, 1, cv2.LINE_AA)

            canvas[y0 + 44 : y0 + 44 + body_h, x0 + 4 : x0 + 4 + left_w] = vis_rgb
            canvas[y0 + 44 : y0 + 44 + body_h, x0 + left_w + 6 : x0 + left_w + 6 + right_w] = p_panel

        writer.write(canvas)
        if i == 0:
            cv2.imwrite(args.out_mp4.replace(".mp4", "_poster.png"), canvas)

    writer.release()
    _transcode_h264(args.out_mp4)
    print(f"[DONE] Rendered {args.out_mp4}", flush=True)


if __name__ == "__main__":
    main()
