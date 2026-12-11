#!/usr/bin/env python3
"""
Stage B1: World Model Parallel Sweep & Confusion Matrix + PDDL Stand-Gate Evaluator
===================================================================================
Evaluates one Stage-B1 configuration from cached Stage-B0 `.pt` tensors across:
- Horizons:      0.1 s (1 hop), 0.5 s (1 hop), 2.0 s (4 consistent visual hops), 5.0 s (10 consistent hops)
- Architectures: `point_transformer`, `dpinet_gaussian`, `dpinet_uniform_edge`
- Data Sources:  `dexycb_human_only`, `vegawuji_robot_only`, `cotrained_1to1`
- Noise & Physics: Gaussian actuator noise on `hand_disp` (`0, 5, 10, 20 mm`), radius (`7.5, 12.0 cm`)
- Outputs ALL 5 Confusion Matrices (`Step 0.5s`, `44-Ep Fixed`, `44-Ep Calibrated`, `P4-P9 Carry`, `P10-P11 Stand-Gate`)
  plus ROC-AUC, PR-AUC, ECE, per-epoch history, and per-episode predictions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("src", "src/world_model", "src/utils"):
    p = os.path.join(_REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dpi_net_models import DPINetWorldModel, PointTransformerWorldModel, build_particle_radius_graph, compute_chamfer_and_emd
from manifest_run4 import ManifestManagerRun4


def _build_samples_for_horizon(records: List[Dict[str, Any]], horizon_sec: float) -> List[Dict[str, Any]]:
    samples = []
    for r in records:
        if abs(horizon_sec - 0.1) < 0.05:
            h1 = r.get("h_01s")
            if h1 is None:
                continue
            steps = [{"hand_p": r["hand_p"], "hand_disp": h1["hand_p"] - r["hand_p"], "gt_obj_p": h1["obj_p"], "fut_cag": h1["caging_xyz"], "fut_stand_mm": h1["stand_dist_mm"]}]
        else:
            n_hops = 1 if horizon_sec <= 0.6 else (4 if horizon_sec <= 2.5 else 10)
            st_list = r.get("steps_05s", [])
            if len(st_list) < n_hops:
                continue
            steps = []
            prev_hp = r["hand_p"]
            for k in range(n_hops):
                cur_s = st_list[k]
                steps.append({
                    "hand_p": prev_hp,
                    "hand_disp": cur_s["hand_p"] - prev_hp,
                    "gt_obj_p": cur_s["obj_p"],
                    "fut_cag": cur_s["caging_xyz"],
                    "fut_stand_mm": cur_s["stand_dist_mm"],
                })
                prev_hp = cur_s["hand_p"]

        samples.append({
            "ep_name": r["ep_name"],
            "is_fail": bool(r["is_fail"]),
            "phase_idx": int(r["phase_idx"]),
            "stand_dist_mm": float(r["stand_dist_mm"]),
            "init_obj_p": r["obj_p"],
            "steps": steps,
        })
    return samples


def _binary_metrics(y_true: List[int], y_pred: List[int], y_score: Optional[List[float]] = None) -> Dict[str, Any]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    tot = max(1, tp + fp + tn + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = 2.0 * prec * rec / max(1e-8, prec + rec)
    out = {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy_pct": round((tp + tn) / tot * 100.0, 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "specificity_pct": round(spec * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
    }
    if y_score is not None and len(set(y_true)) == 2:
        order = np.argsort(-np.array(y_score))
        yt = np.array(y_true)[order]
        tps = np.cumsum(yt == 1)
        fps = np.cumsum(yt == 0)
        tpr = tps / max(1, int((yt == 1).sum()))
        fpr = fps / max(1, int((yt == 0).sum()))
        precs = tps / np.maximum(1, np.arange(1, len(yt) + 1))
        _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        roc_auc = float(_trapz(tpr, fpr))
        pr_auc = float(_trapz(precs, tpr))
        probs = np.clip(np.array(y_score, dtype=np.float32), 0.0, 1.0)
        ece = 0.0
        for b in range(5):
            lo, hi = b * 0.2, (b + 1) * 0.2
            m = (probs >= lo) & (probs < hi if b < 4 else probs <= hi)
            if m.any():
                ece += float(m.mean()) * abs(float(np.array(y_true)[m].mean()) - float(probs[m].mean()))
        out["roc_auc"] = round(roc_auc, 4)
        out["pr_auc"] = round(pr_auc, 4)
        out["ece"] = round(ece, 4)
    return out


def run_stage_b1(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    mgr = ManifestManagerRun4(args.manifest_path) if os.path.exists(args.manifest_path) else None
    if mgr is not None:
        mgr.update_status(args.run_id, "running")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cache_path = os.path.join(args.cache_dir, f"sim_cache_{args.perception_slot}.pt")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)

    sim_train = _build_samples_for_horizon(cache["train_records"], args.horizon_sec)
    sim_test = _build_samples_for_horizon(cache["test_records"], args.horizon_sec)

    # Convert DexYCB 0.5s records to uniform sample dicts (only 1-step when matching human data)
    dex_train = [
        {
            "ep_name": "dexycb", "is_fail": False, "phase_idx": 5, "stand_dist_mm": 0.0,
            "init_obj_p": d["obj_p"],
            "steps": [{"hand_p": d["hand_p"], "hand_disp": d["hand_disp_05s"], "gt_obj_p": d["next_obj_p_05s"], "fut_cag": np.mean(d["hand_p"] + d["hand_disp_05s"], axis=0), "fut_stand_mm": 0.0}],
        }
        for d in cache.get("dexycb_train", [])
    ]

    if args.data_source == "dexycb_human_only":
        train_pool = dex_train if dex_train else sim_train[:max(4, len(sim_train) // 4)]
    elif args.data_source == "vegawuji_robot_only":
        train_pool = sim_train
    else:  # cotrained_1to1
        train_pool = sim_train + dex_train

    if args.arch == "point_transformer":
        model: nn.Module = PointTransformerWorldModel(hidden_dim=128, num_layers=3).to(device)
    elif args.arch == "dpinet_uniform_edge":
        model = DPINetWorldModel(hidden_dim=128, num_layers=3, use_contact_kernel=False).to(device)
    else:
        model = DPINetWorldModel(hidden_dim=128, num_layers=3, use_contact_kernel=True).to(device)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    radius_m = args.radius_cm / 100.0
    hist_f = open(os.path.join(out_dir, "train_history.jsonl"), "w", encoding="utf-8")

    # Pre-limit training batch size gracefully for 2s/5s multi-step so runtime remains fast & bounded
    if args.max_train_samples > 0:
        max_train_per_ep = args.max_train_samples
    elif args.horizon_sec >= 2.0:
        max_train_per_ep = min(len(train_pool), 500)
    else:
        max_train_per_ep = len(train_pool)
    for ep in range(args.epochs):
        t_ep = time.perf_counter()
        model.train()
        perm = np.random.permutation(len(train_pool))[:max_train_per_ep]
        ep_losses = []
        for idx in perm:
            sp = train_pool[int(idx)]
            cur_obj = sp["init_obj_p"]
            loss_acc = torch.tensor(0.0, device=device)
            opt.zero_grad()
            for st in sp["steps"]:
                x_g, ei_g, ea_g, _ = build_particle_radius_graph(
                    st["hand_p"], cur_obj, st["hand_disp"], radius_m=radius_m, device=device
                )
                pred_d = model(x_g, ei_g, ea_g)[60:]
                cur_t = torch.from_numpy(cur_obj).to(device)
                gt_t = torch.from_numpy(st["gt_obj_p"]).to(device)
                pred_next = cur_t + pred_d
                loss_step = nn.functional.mse_loss(pred_next, gt_t)
                loss_acc = loss_acc + loss_step
                cur_obj = pred_next.detach().cpu().numpy()
            loss = loss_acc / max(1, len(sp["steps"]))
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0))
            opt.step()
            ep_losses.append(float(loss.item()))

        hist_f.write(json.dumps({
            "epoch": ep + 1, "train_mse": round(float(np.mean(ep_losses)), 6),
            "epoch_wall_sec": round(time.perf_counter() - t_ep, 2),
        }) + "\n")
    hist_f.close()

    # Evaluate on unseen test set + train calibration set
    model.eval()
    noise_m = args.noise_mm / 1000.0

    def _eval_split(samples: List[Dict[str, Any]], inject_noise: bool) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        rows, mses, cds, emds, f15s, lats = [], [], [], [], [], []
        with torch.no_grad():
            for sp in samples:
                t_s = time.perf_counter()
                cur_obj = sp["init_obj_p"]
                n_ce_last = 0
                for st in sp["steps"]:
                    hdisp = st["hand_disp"]
                    if inject_noise and noise_m > 0.0:
                        hdisp = hdisp + np.random.normal(0.0, noise_m, size=hdisp.shape).astype(np.float32)
                    x_g, ei_g, ea_g, n_ce_last = build_particle_radius_graph(
                        st["hand_p"], cur_obj, hdisp, radius_m=radius_m, device=device
                    )
                    pred_d = model(x_g, ei_g, ea_g)[60:]
                    cur_t = torch.from_numpy(cur_obj).to(device)
                    pred_next = cur_t + pred_d
                    cur_obj = pred_next.cpu().numpy()
                lats.append((time.perf_counter() - t_s) * 1000.0)

                last_st = sp["steps"][-1]
                pred_t = torch.from_numpy(cur_obj).to(device)
                gt_t = torch.from_numpy(last_st["gt_obj_p"]).to(device)
                mse_val = float(nn.functional.mse_loss(pred_t, gt_t).item()) * 1e3
                cd_t, emd_t = compute_chamfer_and_emd(pred_t, gt_t)
                d_p2g = torch.cdist(pred_t, gt_t).min(dim=1)[0]
                d_g2p = torch.cdist(gt_t, pred_t).min(dim=1)[0]
                p15 = float((d_p2g < 0.015).float().mean().item())
                r15 = float((d_g2p < 0.015).float().mean().item())
                f15 = (2.0 * p15 * r15 / (p15 + r15) * 100.0) if (p15 + r15) > 0 else 0.0
                mses.append(mse_val)
                cds.append(float(cd_t.item()) * 1e3)
                emds.append(float(emd_t.item()) * 1e3)
                f15s.append(f15)

                pred_pip_c = np.mean(cur_obj[:65], axis=0)
                obs_pip_c = np.mean(last_st["gt_obj_p"][:65], axis=0)
                fut_cag = last_st["fut_cag"]
                pred_dist_mm = float(np.linalg.norm(pred_pip_c - fut_cag) * 1000.0)
                obs_dist_mm = float(np.linalg.norm(obs_pip_c - fut_cag) * 1000.0)
                pred_risk = float(np.clip((pred_dist_mm - 55.0) / 95.0, 0.0, 1.0))
                obs_risk = float(np.clip((obs_dist_mm - 55.0) / 95.0, 0.0, 1.0))

                # P10-P11 Tool-to-Stand Gate: nominal release if pipette is at/near stand fixture (<120 mm)
                pred_stand_mm = float(np.linalg.norm(pred_pip_c - np.array([0.05, 0.48, 0.94], dtype=np.float32)) * 1000.0)
                gated_risk = 0.0 if (sp["phase_idx"] >= 7 and pred_stand_mm < 130.0) else pred_risk

                rows.append({
                    "ep_name": sp["ep_name"],
                    "is_fail": sp["is_fail"],
                    "phase_idx": sp["phase_idx"],
                    "cross_edges": n_ce_last,
                    "pred_dist_mm": round(pred_dist_mm, 2),
                    "obs_dist_mm": round(obs_dist_mm, 2),
                    "pred_stand_mm": round(pred_stand_mm, 2),
                    "pred_risk": round(pred_risk, 4),
                    "obs_risk": round(obs_risk, 4),
                    "pddl_gated_risk": round(gated_risk, 4),
                })

        lat_a = np.array(lats if lats else [0.0], dtype=np.float32)
        summary = {
            "num_eval": len(rows),
            "mse_x1e3": round(float(np.mean(mses)), 4) if mses else 0.0,
            "cd_x1e3": round(float(np.mean(cds)), 4) if cds else 0.0,
            "emd_x1e3": round(float(np.mean(emds)), 4) if emds else 0.0,
            "f15mm_pct": round(float(np.mean(f15s)), 2) if f15s else 0.0,
            "mean_ms": round(float(np.mean(lat_a)), 3),
            "p95_ms": round(float(np.percentile(lat_a, 95)), 3),
        }
        return rows, summary

    tr_rows, _ = _eval_split(sim_train, inject_noise=False)
    te_rows, te_geom = _eval_split(sim_test, inject_noise=True)

    def _agg_eps(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_ep: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_ep.setdefault(r["ep_name"], []).append(r)
        eps = []
        for ep, ticks in sorted(by_ep.items()):
            late = [t for t in ticks if t["phase_idx"] >= 7] or ticks
            carry = [t for t in ticks if 3 <= t["phase_idx"] <= 6] or ticks
            eps.append({
                "ep_name": ep,
                "is_fail": 1 if ticks[0]["is_fail"] else 0,
                "late_mean_risk": float(np.mean([t["pred_risk"] for t in late])),
                "late_max_risk": float(np.max([t["pred_risk"] for t in late])),
                "carry_peak_risk": float(np.max([t["pred_risk"] for t in carry])),
                "pddl_gated_late_mean": float(np.mean([t["pddl_gated_risk"] for t in late])),
            })
        return eps

    tr_eps = _agg_eps(tr_rows)
    te_eps = _agg_eps(te_rows)
    nom_tr = [e["late_mean_risk"] for e in tr_eps if e["is_fail"] == 0]
    fail_tr = [e["late_mean_risk"] for e in tr_eps if e["is_fail"] == 1]
    cal_th = float(np.clip(0.5 * (np.mean(nom_tr) + np.mean(fail_tr)), 0.15, 0.85)) if (nom_tr and fail_tr) else 0.70

    # Write detailed test predictions JSONL
    with open(os.path.join(out_dir, "predictions_test.jsonl"), "w", encoding="utf-8") as pf:
        for r in te_rows:
            pf.write(json.dumps(r) + "\n")

    ep_gt = [e["is_fail"] for e in te_eps]
    cm_dict = {
        "step_level_detachment_120mm": _binary_metrics([1 if r["obs_risk"] > 0.70 else 0 for r in te_rows], [1 if r["pred_risk"] > 0.70 else 0 for r in te_rows], [r["pred_risk"] for r in te_rows]),
        "episode_44_fixed_070": _binary_metrics(ep_gt, [1 if e["late_max_risk"] > 0.70 else 0 for e in te_eps], [e["late_max_risk"] for e in te_eps]),
        "episode_44_calibrated_mean": _binary_metrics(ep_gt, [1 if e["late_mean_risk"] >= cal_th else 0 for e in te_eps], [e["late_mean_risk"] for e in te_eps]),
        "episode_44_carry_p4_p9_peak": _binary_metrics(ep_gt, [1 if e["carry_peak_risk"] > 0.70 else 0 for e in te_eps], [e["carry_peak_risk"] for e in te_eps]),
        "episode_44_p10_p11_stand_gated_pddl": _binary_metrics(ep_gt, [1 if e["pddl_gated_late_mean"] >= 0.45 else 0 for e in te_eps], [e["pddl_gated_late_mean"] for e in te_eps]),
        "train_calibrated_threshold": round(cal_th, 4),
    }

    peak_vram = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3) if (device.type == "cuda") else 0.0
    n_params = int(sum(p.numel() for p in model.parameters()))
    metrics = {
        "run_id": args.run_id,
        "stage": "B1",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "params": {
            "horizon_sec": args.horizon_sec,
            "arch": args.arch,
            "data_source": args.data_source,
            "perception_slot": args.perception_slot,
            "use_cross_view": bool(args.cross_view),
            "noise_mm": args.noise_mm,
            "radius_cm": args.radius_cm,
            "seed": args.seed,
            "train_samples": len(train_pool),
            "test_samples": len(sim_test),
        },
        "geometry_3d": te_geom,
        "confusion_matrices": cm_dict,
        "system": {
            "device": str(device),
            "peak_vram_gb": peak_vram,
            "params_total": n_params,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "mean_ms": te_geom["mean_ms"],
            "p95_ms": te_geom["p95_ms"],
            "hz": round(1000.0 / max(te_geom["mean_ms"], 1e-3), 2),
        },
    }
    with open(os.path.join(out_dir, "run_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if mgr is not None:
        mgr.update_status(args.run_id, "completed", peak_vram_gb=peak_vram, wall_sec=metrics["system"]["wall_sec"], completed_at=metrics["completed_at"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B1 World Model Runner")
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--manifest_path", type=str, default="runs/manifest_run4.json")
    parser.add_argument("--cache_dir", type=str, default=os.path.join(os.path.expanduser("~"), "scratch", "capstone_datasets", "run4_cache"))
    parser.add_argument("--horizon_sec", type=float, default=0.5)
    parser.add_argument("--arch", type=str, default="dpinet_gaussian")
    parser.add_argument("--data_source", type=str, default="cotrained_1to1")
    parser.add_argument("--perception_slot", type=str, default="winner_1")
    parser.add_argument("--cross_view", type=int, default=1)
    parser.add_argument("--noise_mm", type=float, default=0.0)
    parser.add_argument("--radius_cm", type=float, default=12.0)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--max_train_samples", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    m = run_stage_b1(args)
    print(json.dumps({"run_id": m["run_id"], "geometry_3d": m["geometry_3d"], "step_cm": m["confusion_matrices"]["step_level_detachment_120mm"]}, indent=2))


if __name__ == "__main__":
    main()
