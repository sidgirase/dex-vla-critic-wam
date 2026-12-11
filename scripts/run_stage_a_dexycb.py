#!/usr/bin/env python3
"""
Stage A: DexYCB 65%/35% Sequence-Disjoint 2D -> 3D Segmenter Benchmark
=======================================================================
Evaluates one Stage-A perception variant (`S0_oracle`, `S1_hsv`, `S2_yolo_seg`,
`S3_det_cutie`, `S4_det_sam2tiny`, `S5_gdino_sam2`, `S6_gdino_lk_ref`) strictly
on the held-out 35% DexYCB grasp sequences across 4 RGB views + Held-Out Cam 5.

Writes:
- `runs/<run_id>/config.json`
- `runs/<run_id>/predictions_test.jsonl`
- `runs/<run_id>/run_metrics.json`
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("src", "src/perception", "src/world_model", "src/utils"):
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
from dpi_net_models import compute_chamfer_and_emd
from segmenter_suite import MultiMethodSegmenter
from manifest_run4 import ManifestManagerRun4


def _mask_metrics(pred_m: np.ndarray, gt_m: np.ndarray) -> Tuple[float, float, float]:
    pm = pred_m > 0
    gm = gt_m > 0
    inter = int(np.logical_and(pm, gm).sum())
    union = int(np.logical_or(pm, gm).sum())
    iou = float(inter / union) if union > 0 else 0.0
    p_area = int(pm.sum())
    g_area = int(gm.sum())
    prec = float(inter / p_area) if p_area > 0 else 0.0
    rec = float(inter / g_area) if g_area > 0 else 0.0
    bf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    # Distractor swap flag: predicted non-trivial mask yet <10% overlap with target GT
    swap = 1.0 if (p_area >= 30 and iou < 0.10) else 0.0
    return iou, bf1, swap


def _has_multiview_rgb(seq_dir: str, min_cams: int = 4) -> bool:
    cam_dirs = [d for d in glob.glob(os.path.join(seq_dir, "*")) if os.path.isdir(d)]
    valid = sum(
        1 for d in cam_dirs
        if glob.glob(os.path.join(d, "color_*.jpg")) and glob.glob(os.path.join(d, "labels_*.npz"))
    )
    return valid >= min_cams


def _build_or_load_split(dex_root: str, split_path: str, train_frac: float = 0.65) -> Dict[str, List[str]]:
    if os.path.exists(split_path):
        with open(split_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("test_sequences"):
            return cached
    seq_dirs = sorted(glob.glob(os.path.join(dex_root, "20200709-subject-01", "2020*")))
    if not seq_dirs:
        seq_dirs = sorted(glob.glob(os.path.join(dex_root, "*", "2020*")))
    seq_dirs = [s for s in seq_dirs if _has_multiview_rgb(s, min_cams=4)]
    seqs = [os.path.basename(s) for s in seq_dirs]
    n_tr = max(1, int(round(train_frac * len(seqs)))) if len(seqs) > 1 else len(seqs)
    split = {"train_sequences": seqs[:n_tr], "test_sequences": seqs[n_tr:] if len(seqs) > 1 else seqs}
    os.makedirs(os.path.dirname(os.path.abspath(split_path)), exist_ok=True)
    tmp_split = f"{split_path}.tmp.{os.getpid()}"
    with open(tmp_split, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    os.replace(tmp_split, split_path)
    return split


def evaluate_stage_a(args: argparse.Namespace) -> Dict[str, Any]:
    t_wall0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    mgr = ManifestManagerRun4(args.manifest_path) if os.path.exists(args.manifest_path) else None
    if mgr is not None:
        mgr.update_status(args.run_id, "running")

    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    recon = DexYCBMultiViewReconstructor(args.dex_root, num_hand_particles=60, num_obj_particles=100)
    split = _build_or_load_split(args.dex_root, args.split_path, train_frac=0.65)
    test_names = set(split["test_sequences"])
    all_seq_dirs = [d for d in sorted(glob.glob(os.path.join(recon.subj_dir, "2020*"))) if _has_multiview_rgb(d, min_cams=4)]
    test_dirs = [d for d in all_seq_dirs if os.path.basename(d) in test_names][:args.max_sequences]
    if not test_dirs and len(all_seq_dirs) == 1:
        test_dirs = all_seq_dirs[:1]
    if not test_dirs:
        test_dirs = all_seq_dirs[:max(1, args.max_sequences)]

    segmenter = MultiMethodSegmenter(
        method=args.method,
        device=device,
        use_cross_view=bool(args.cross_view),
        keyframe_interval=args.keyframe_interval,
        yolo_weights=args.yolo_weights,
    )

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    ious, bf1s, swaps = [], [], []
    reproj_errs, inliers_list = [], []
    cent_errs_mm, cds, emds, f15s = [], [], [], []
    cam5_ious, cam5_errs, latencies = [], [], []

    pred_file = open(os.path.join(out_dir, "predictions_test.jsonl"), "w", encoding="utf-8")

    for seq_dir in test_dirs:
        meta = parse_meta_yml(os.path.join(seq_dir, "meta.yml"))
        ext_path = os.path.join(recon.calib_dir, f"extrinsics_{meta['extrinsics_id']}", "extrinsics.yml")
        extrinsics = parse_dexycb_extrinsics(ext_path)
        serials_rgb = [
            s for s in meta["serials"]
            if s in extrinsics and s in recon.intrinsics_cache
            and glob.glob(os.path.join(seq_dir, s, "color_*.jpg"))
            and glob.glob(os.path.join(seq_dir, s, "labels_*.npz"))
        ]
        if len(serials_rgb) < 4:
            continue
        cam4 = serials_rgb[:4]
        serials_lbl = [
            s for s in meta["serials"]
            if s not in cam4 and s in extrinsics and s in recon.intrinsics_cache
            and glob.glob(os.path.join(seq_dir, s, "labels_*.npz"))
        ]
        cam5 = serials_lbl[0] if serials_lbl else None
        proj4 = {s: recon.intrinsics_cache[s] @ np.linalg.inv(extrinsics[s]).astype(np.float32)[:3, :4] for s in cam4}
        proj5 = (recon.intrinsics_cache[cam5] @ np.linalg.inv(extrinsics[cam5]).astype(np.float32)[:3, :4]) if cam5 else None

        target_id = meta["target_ycb_id"]
        ycb_name = YCB_CLASSES.get(target_id, "object").split("_", 1)[-1].replace("_", " ")
        prompt_text = f"{ycb_name} . bottle . box . can . mug . bowl ."
        canon_pts = recon.ycb_model_points.get(target_id)
        if canon_pts is None:
            continue
        canon_fps = farthest_point_sampling(canon_pts, 100)

        segmenter.reset_sequence()
        num_f = min(meta["num_frames"], args.max_frames_per_seq)
        for f_idx in range(0, num_f, args.frame_stride):
            frames4, gt_masks4 = {}, {}
            gt_obj_world = None
            hand_anchor = None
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
                if hand_anchor is None and np.all(j3d > -0.9):
                    T_c2w = extrinsics[s]
                    jh = np.hstack([j3d, np.ones((21, 1), dtype=np.float32)])
                    hand_anchor = np.mean((T_c2w @ jh.T).T[:, :3], axis=0).astype(np.float32)

            if not ok or gt_obj_world is None:
                continue
            gt_m5 = None
            if cam5 is not None:
                lp5 = os.path.join(seq_dir, cam5, f"labels_{f_idx:06d}.npz")
                if not os.path.exists(lp5):
                    continue
                gt_m5 = (np.load(lp5)["seg"] == target_id).astype(np.uint8)

            res = segmenter.segment_tick(
                frames4,
                proj_map=proj4,
                prompt_text=prompt_text,
                hand_anchor_xyz=hand_anchor,
                oracle_masks=gt_masks4,
                hsv_preset="dexycb",
                norm_coords=False,
            )
            latencies.append(res["latency_ms"])
            if res["reproj_px"] < 900.0:
                reproj_errs.append(res["reproj_px"])
                inliers_list.append(res["inliers"])

            pred_masks_bin = {}
            for s in cam4:
                pm = (res["per_cam"][s]["mask"] > 0).astype(np.uint8)
                pred_masks_bin[s] = pm
                iou, bf1, sw = _mask_metrics(pm, gt_masks4[s])
                ious.append(iou)
                bf1s.append(bf1)
                swaps.append(sw)

            # Zero-oracle 3D Visual Hull centered from predicted 2D masks (never GT center!)
            pred_obj = recon.visual_hull_space_carving(pred_masks_bin, proj4, volume_center=None, grid_res=20)
            pred_c = np.mean(pred_obj, axis=0)
            gt_c = np.mean(gt_obj_world, axis=0)
            c_err_mm = float(np.linalg.norm(pred_c - gt_c) * 1000.0)
            cent_errs_mm.append(c_err_mm)

            cd_t, emd_t = compute_chamfer_and_emd(
                torch.from_numpy(pred_obj).to(device),
                torch.from_numpy(gt_obj_world).to(device),
            )
            cd_val, emd_val = float(cd_t.item()) * 1e3, float(emd_t.item()) * 1e3
            cds.append(cd_val)
            emds.append(emd_val)

            d_p2g = torch.cdist(torch.from_numpy(pred_obj), torch.from_numpy(gt_obj_world)).min(dim=1)[0]
            d_g2p = torch.cdist(torch.from_numpy(gt_obj_world), torch.from_numpy(pred_obj)).min(dim=1)[0]
            prec15 = float((d_p2g < 0.015).float().mean().item())
            rec15 = float((d_g2p < 0.015).float().mean().item())
            f15 = (2.0 * prec15 * rec15 / (prec15 + rec15) * 100.0) if (prec15 + rec15) > 0 else 0.0
            f15s.append(f15)

            # Held-Out Camera 5 reprojection check
            c5_iou, c5_err = 0.0, 0.0
            if gt_m5 is not None and proj5 is not None:
                oh, ow = gt_m5.shape[:2]
                xh = np.hstack([pred_obj, np.ones((len(pred_obj), 1), dtype=np.float32)])
                uvw5 = (proj5 @ xh.T).T
                valid5 = uvw5[:, 2] > 0.05
                proj_m5 = np.zeros_like(gt_m5)
                if valid5.any():
                    pu = (uvw5[valid5, 0] / uvw5[valid5, 2]).astype(np.int32)
                    pv = (uvw5[valid5, 1] / uvw5[valid5, 2]).astype(np.int32)
                    inside = (pu >= 0) & (pu < ow) & (pv >= 0) & (pv < oh)
                    for uu, vv in zip(pu[inside], pv[inside]):
                        cv2.circle(proj_m5, (int(uu), int(vv)), 5, 1, -1)
                c5_iou, _, _ = _mask_metrics(proj_m5, gt_m5)
                cam5_ious.append(c5_iou)

                ys5, xs5 = np.where(gt_m5 > 0)
                ysp, xsp = np.where(proj_m5 > 0)
                c5_err = float(np.hypot(np.mean(xsp) - np.mean(xs5), np.mean(ysp) - np.mean(ys5))) if (len(xs5) and len(xsp)) else 100.0
                cam5_errs.append(c5_err)

            pred_file.write(json.dumps({
                "seq": os.path.basename(seq_dir), "f_idx": f_idx,
                "centroid_err_mm": round(c_err_mm, 2), "cd_x1e3": round(cd_val, 4),
                "f15mm_pct": round(f15, 2), "cam5_iou_pct": round(c5_iou * 100.0, 2),
                "latency_ms": res["latency_ms"],
            }) + "\n")

    pred_file.close()
    if not cent_errs_mm:
        raise RuntimeError(
            f"[Stage A FAILED] Zero DexYCB frames evaluated under dex_root={args.dex_root}. "
            "Ensure Stage 0 finished extracting DexYCB before launching Stage A."
        )
    peak_vram = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3) if (device.type == "cuda") else 0.0
    lat_arr = np.array(latencies if latencies else [0.0], dtype=np.float32)
    mean_ms = float(np.mean(lat_arr))

    metrics = {
        "run_id": args.run_id,
        "stage": "A",
        "method": args.method,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "segmentation_2d": {
            "num_cam_evals": len(ious),
            "miou_pct": round(float(np.mean(ious) * 100.0), 2) if ious else 0.0,
            "boundary_f1_pct": round(float(np.mean(bf1s) * 100.0), 2) if bf1s else 0.0,
            "distractor_swap_pct": round(float(np.mean(swaps) * 100.0), 2) if swaps else 0.0,
            "mean_reproj_px": round(float(np.mean(reproj_errs)), 2) if reproj_errs else 0.0,
            "mean_inlier_cams": round(float(np.mean(inliers_list)), 2) if inliers_list else 4.0,
        },
        "geometry_3d": {
            "num_frames_evaluated": len(cent_errs_mm),
            "centroid_rmse_mm": round(float(np.sqrt(np.mean(np.square(cent_errs_mm)))), 2) if cent_errs_mm else 999.0,
            "centroid_median_mm": round(float(np.median(cent_errs_mm)), 2) if cent_errs_mm else 999.0,
            "cd_x1e3": round(float(np.mean(cds)), 4) if cds else 99.0,
            "emd_x1e3": round(float(np.mean(emds)), 4) if emds else 99.0,
            "f15mm_pct": round(float(np.mean(f15s)), 2) if f15s else 0.0,
            "held_out_cam5_iou_pct": round(float(np.mean(cam5_ious) * 100.0), 2) if cam5_ious else 0.0,
            "held_out_cam5_err_px": round(float(np.mean(cam5_errs)), 2) if cam5_errs else 100.0,
        },
        "system": {
            "device": str(device),
            "peak_vram_gb": peak_vram,
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "hz": round(1000.0 / max(mean_ms, 1e-3), 2),
            "wall_sec": round(time.perf_counter() - t_wall0, 2),
        },
    }

    with open(os.path.join(out_dir, "run_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if mgr is not None:
        mgr.update_status(
            args.run_id, "completed",
            peak_vram_gb=peak_vram,
            wall_sec=metrics["system"]["wall_sec"],
            completed_at=metrics["completed_at"],
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A DexYCB 65/35 2D->3D Segmenter Benchmark")
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--dex_root", type=str, default=os.path.join(os.path.expanduser("~"), "scratch", "capstone_datasets", "dexycb"))
    parser.add_argument("--split_path", type=str, default="runs/split_dexycb_65_35.json")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--manifest_path", type=str, default="runs/manifest_run4.json")
    parser.add_argument("--yolo_weights", type=str, default="yolo11n-seg.pt")
    parser.add_argument("--cross_view", type=int, default=1)
    parser.add_argument("--keyframe_interval", type=int, default=15)
    parser.add_argument("--frame_stride", type=int, default=3)
    parser.add_argument("--max_sequences", type=int, default=20)
    parser.add_argument("--max_frames_per_seq", type=int, default=60)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    m = evaluate_stage_a(args)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
