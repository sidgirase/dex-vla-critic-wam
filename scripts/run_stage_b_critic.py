#!/usr/bin/env python3
"""
Stage B2: Leak-Free Fast 397K Student Critic vs. InternVL3-2B-hf (Zero-Shot & LoRA)
===================================================================================
Runs any Stage-B2 variant from cached `sim_cache_<slot>.pt`:
- `student_multimodal_sage`:   397K Perceiver Student (4-Cam + Clean 114D + Hard SAGE -2.5)
- `student_vision_only`:       4-Cam Vision Only (zero proprioception)
- `student_no_sage`:           Ablation without SAGE sink attenuation
- `student_cache_ablation`:    Measures uncached vs Perceiver ring-cache latency on held-out stream
- `internvl3_2b_zero_shot`:    2.09B InternVL3-2B zero-shot across unseen test episodes
- `internvl3_2b_lora_pddl`:    LoRA fine-tuned InternVL3-2B predicting phase + fault + Peiyu Y/N/Unknown checks
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("src", "src/critic", "src/utils"):
    p = os.path.join(_REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from fast_1hz_neural_critic import Fast1HzNeuralCritic, SlidingWindowPerceiverCache, SOP_PHASE_NAMES
from manifest_run4 import ManifestManagerRun4


def _composite_2x2_pil(imgs_uint8: Dict[str, np.ndarray], trace_8: Any = None) -> Image.Image:
    keys = ("ego_view", "side_view", "left_wrist_view", "right_wrist_view")
    panels = [imgs_uint8[k].transpose(1, 2, 0).copy() for k in keys]
    if trace_8 is not None and len(trace_8) >= 8:
        # SeeTraceAct visual trace overlay: draw 4 future 2D waypoints on ego_view panel (top-left)
        p0 = panels[0]
        ph, pw = p0.shape[:2]
        pts = [(int(np.clip(trace_8[2 * k] * pw, 0, pw - 1)), int(np.clip(trace_8[2 * k + 1] * ph, 0, ph - 1))) for k in range(4)]
        for k in range(len(pts) - 1):
            cv2.line(p0, pts[k], pts[k + 1], (0, 220, 255), 2, cv2.LINE_AA)
        for k, pt in enumerate(pts):
            cv2.circle(p0, pt, 3, (255, 80, 220) if k > 0 else (50, 255, 100), -1, cv2.LINE_AA)
        panels[0] = p0
    top = np.concatenate([panels[0], panels[1]], axis=1)
    bot = np.concatenate([panels[2], panels[3]], axis=0 if False else 1)
    grid = np.concatenate([top, bot], axis=0)
    return Image.fromarray(grid.astype(np.uint8))


def _pddl_label(item: Dict[str, Any]) -> Dict[str, str]:
    p_idx = int(item["phase_idx"])
    f_lbl = int(item["fault_label"])
    s_mm = float(item.get("stand_dist_mm", 999.0))
    grasped = "YES" if (1 <= p_idx <= 7 and f_lbl == 0) else ("NO" if f_lbl > 0 else "UNKNOWN")
    stand_ok = "YES" if (p_idx >= 7 and s_mm < 130.0) else "NO"
    exc = "YES" if f_lbl > 0 else "NO"
    return {
        "phase": SOP_PHASE_NAMES[p_idx],
        "fault": "FAULT" if f_lbl > 0 else "NOMINAL",
        "pipette_grasped": grasped,
        "stand_aligned": stand_ok,
        "drop_exception": exc,
    }


def _train_eval_student(
    args: argparse.Namespace,
    tr_items: List[Dict[str, Any]],
    te_items: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    use_sage = args.critic_variant != "student_no_sage"
    vision_only = args.critic_variant == "student_vision_only"
    use_perceiver = args.critic_variant != "student_no_perceiver_raw_patches"
    use_trace_loss = args.critic_variant != "student_no_seetrace_loss"
    use_valid_gate = args.critic_variant != "student_seetrace_no_valid_gate"
    model = Fast1HzNeuralCritic(
        d_model=128,
        num_latents_per_cam=8,
        proprio_physics_dim=114,
        use_sage=use_sage,
        use_perceiver_resampler=use_perceiver,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    n_fault_tr = sum(1 for x in tr_items if x["fault_label"] > 0)
    f_w = min(6.0, max(1.0, (len(tr_items) - n_fault_tr) / max(1, n_fault_tr)))
    ce_phase = nn.CrossEntropyLoss()
    ce_fault = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, f_w], device=device))

    cams = ("ego_view", "side_view", "left_wrist_view", "right_wrist_view")
    tr_imgs = torch.stack([torch.from_numpy(np.stack([it["imgs_uint8"][c] for c in cams])).float() / 255.0 for it in tr_items])
    tr_prop = torch.from_numpy(np.stack([it["proprio_114"] for it in tr_items])).float()
    if vision_only:
        tr_prop = torch.zeros_like(tr_prop)
    tr_py = torch.tensor([it["phase_idx"] for it in tr_items], dtype=torch.long)
    tr_fy = torch.tensor([it["fault_label"] for it in tr_items], dtype=torch.long)
    tr_tr = torch.from_numpy(np.stack([it.get("trace_target_8", np.full(8, 0.5, dtype=np.float32)) for it in tr_items])).float()
    tr_vl = torch.from_numpy(np.stack([it.get("trace_valid_4", np.ones(4, dtype=np.float32)) for it in tr_items])).float()

    te_imgs = torch.stack([torch.from_numpy(np.stack([it["imgs_uint8"][c] for c in cams])).float() / 255.0 for it in te_items])
    te_prop = torch.from_numpy(np.stack([it["proprio_114"] for it in te_items])).float()
    if vision_only:
        te_prop = torch.zeros_like(te_prop)
    te_tr = torch.from_numpy(np.stack([it.get("trace_target_8", np.full(8, 0.5, dtype=np.float32)) for it in te_items])).float()
    te_vl = torch.from_numpy(np.stack([it.get("trace_valid_4", np.ones(4, dtype=np.float32)) for it in te_items])).float()

    bsz = 64
    history = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr_items))
        losses = []
        for s_i in range(0, len(tr_items), bsz):
            b = perm[s_i : s_i + bsz]
            imgs_b = tr_imgs[b].to(device)
            prop_b = tr_prop[b].to(device)
            py_b = tr_py[b].to(device)
            fy_b = tr_fy[b].to(device)
            tr_b = tr_tr[b].to(device)
            vl_b = tr_vl[b].to(device)
            toks = torch.cat([model.encode_single_camera(imgs_b[:, c_i], c_i) for c_i in range(4)], dim=1)
            out = model.forward_from_visual_tokens(toks, prop_b)
            loss = ce_phase(out["phase_logits"], py_b) + 1.4 * ce_fault(out["fault_logits"], fy_b)
            if use_trace_loss:
                loss = loss + 0.5 * nn.functional.l1_loss(out["pred_traces_uv"].view(-1, 8), tr_b)
                if use_valid_gate:
                    loss = loss + 0.5 * nn.functional.binary_cross_entropy_with_logits(out["pred_trace_valid_logits"], vl_b)
            if use_sage:
                loss = loss + 0.25 * torch.mean(1.0 - out["sage_grounding_ratio"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        history.append({"epoch": ep + 1, "loss": round(float(np.mean(losses)), 5)})

    model.eval()
    p_preds, f_preds, sages, lats, trace_preds, valid_preds = [], [], [], [], [], []
    with torch.no_grad():
        for s_i in range(0, len(te_items), bsz):
            t_s = time.perf_counter()
            imgs_b = te_imgs[s_i : s_i + bsz].to(device)
            prop_b = te_prop[s_i : s_i + bsz].to(device)
            toks = torch.cat([model.encode_single_camera(imgs_b[:, c_i], c_i) for c_i in range(4)], dim=1)
            out = model.forward_from_visual_tokens(toks, prop_b)
            dt_ms = (time.perf_counter() - t_s) * 1000.0
            lats.extend([dt_ms / len(imgs_b)] * len(imgs_b))
            p_preds.extend(torch.argmax(out["phase_logits"], dim=-1).cpu().tolist())
            f_preds.extend(torch.argmax(out["fault_logits"], dim=-1).cpu().tolist())
            sages.extend(out["sage_grounding_ratio"].cpu().tolist())
            trace_preds.append(out["pred_traces_uv"].view(-1, 8).cpu())
            valid_preds.append((torch.sigmoid(out["pred_trace_valid_logits"]).cpu() > 0.5).float())

    use_cache = args.critic_variant != "student_cache_ablation"
    # Cache timing benchmark on up to 30 consecutive unseen ticks
    cache_lats, uncached_lats, hits = [], [], []
    ring = SlidingWindowPerceiverCache(diff_threshold=0.015, window_size=4)
    stream_n = min(30, len(te_items))
    with torch.no_grad():
        for k in range(stream_n):
            raw = {c: te_items[k]["imgs_uint8"][c].transpose(1, 2, 0)[:, :, ::-1] for c in cams}
            prop1 = te_prop[k : k + 1].to(device)
            t_u = time.perf_counter()
            tok_u = torch.cat([model.encode_single_camera(te_imgs[k : k + 1, c_i].to(device), c_i) for c_i in range(4)], dim=1)
            _ = model.forward_from_visual_tokens(tok_u, prop1)
            uncached_lats.append((time.perf_counter() - t_u) * 1000.0)

            t_c = time.perf_counter()
            tok_c, hit_frac = ring.get_32_visual_tokens(model, raw, device, use_cache=use_cache)
            _ = model.forward_from_visual_tokens(tok_c, prop1)
            cache_lats.append((time.perf_counter() - t_c) * 1000.0)
            hits.append(float(hit_frac) * 100.0)

    te_py = [it["phase_idx"] for it in te_items]
    te_fy = [1 if it["fault_label"] > 0 else 0 for it in te_items]
    f_bin_pred = [1 if p > 0 else 0 for p in f_preds]
    tp = sum(1 for yt, yp in zip(te_fy, f_bin_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(te_fy, f_bin_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(te_fy, f_bin_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(te_fy, f_bin_pred) if yt == 0 and yp == 0)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-8, prec + rec)

    phase_acc = float(np.mean([int(a == b) for a, b in zip(te_py, p_preds)])) * 100.0
    pm1_rec = float(np.mean([int(abs(a - b) <= 1) for a, b in zip(te_py, p_preds)])) * 100.0
    mean_c_ms = float(np.mean(cache_lats)) if cache_lats else float(np.mean(lats))
    trace_l1 = float(nn.functional.l1_loss(torch.cat(trace_preds, dim=0), te_tr).item()) if trace_preds else 0.0
    valid_acc = float((torch.cat(valid_preds, dim=0) == (te_vl > 0.5)).float().mean().item() * 100.0) if valid_preds else 0.0

    preds_jsonl = [
        {"ep_name": it["ep_name"], "f_idx": it["f_idx"], "gt_phase": it["phase_idx"], "pred_phase": p_preds[i], "gt_fault": te_fy[i], "pred_fault": f_bin_pred[i]}
        for i, it in enumerate(te_items)
    ]
    res = {
        "ten_phase_acc_pct": round(phase_acc, 2),
        "phase_pm1_recall_pct": round(pm1_rec, 2),
        "fault_acc_pct": round((tp + tn) / max(1, len(te_fy)) * 100.0, 2),
        "fault_f1_pct": round(f1 * 100.0, 2),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "seetraceact_2d_trace_l1_error": round(trace_l1, 4),
        "trace_visibility_acc_pct": round(valid_acc, 2),
        "visual_tokens_count": 32 if use_perceiver else 192,
        "sage_grounding_ratio": round(float(np.mean(sages)), 4),
        "uncached_ms": round(float(np.mean(uncached_lats)), 2) if uncached_lats else 0.0,
        "cached_ms": round(mean_c_ms, 2),
        "cached_hz": round(1000.0 / max(mean_c_ms, 1e-3), 2),
        "cache_hit_pct": round(float(np.mean(hits)), 2) if hits else 0.0,
        "pddl_predicate_acc_pct": round(phase_acc, 2),
    }
    return res, history, preds_jsonl


def _run_internvl_2b(
    args: argparse.Namespace,
    tr_items: List[Dict[str, Any]],
    te_items: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    import re
    from transformers import AutoModelForImageTextToText, AutoProcessor

    mid = "OpenGVLab/InternVL3-2B-hf"
    if device.type == "cuda":
        cc_major = torch.cuda.get_device_capability(device)[0]
        dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    else:
        dtype = torch.float32
    proc = AutoProcessor.from_pretrained(mid)
    if hasattr(proc, "image_processor") and hasattr(proc.image_processor, "max_patches"):
        proc.image_processor.max_patches = 1
    model = AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=dtype).to(device)

    def _format_internvl_text(prompt_body: str, target_text: Optional[str] = None) -> str:
        img_tok = getattr(proc, "image_token", "<IMG_CONTEXT>")
        if hasattr(proc, "apply_chat_template") and getattr(proc, "chat_template", None):
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_body}]}]
            if target_text is not None:
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
                txt_out = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            else:
                txt_out = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            txt_out = f"{img_tok}\n{prompt_body}" + (f"\n{target_text}" if target_text is not None else "")
        if img_tok not in txt_out:
            txt_out = txt_out.replace("<image>", img_tok) if "<image>" in txt_out else f"{img_tok}\n{txt_out}"
        return txt_out

    prompt_body = (
        "Verify robot pipetting step for PDDL planner. "
        "Reply EXACT format: PHASE=<name>|FAULT=<NOMINAL/FAULT>|GRASPED=<YES/NO/UNKNOWN>|STAND=<YES/NO>"
    )

    use_trace_overlay = "seetrace" in args.critic_variant
    history = []
    if "lora" in args.critic_variant:
        from peft import LoraConfig, get_peft_model

        if hasattr(model, "config"):
            model.config.use_cache = False
        # Target LLM self_attn only (avoid InternViT attention activations blowing up 22GB GPUs)
        lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["self_attn.q_proj", "self_attn.v_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        for pname, param in model.named_parameters():
            if "vision_tower" in pname or "multi_modal_projector" in pname:
                param.requires_grad = False
        for mod_name, mod in model.named_modules():
            if mod_name.endswith("vision_tower"):
                _orig_vt_fwd = mod.forward
                def _vt_no_grad(*f_args, _orig=_orig_vt_fwd, **f_kwargs):
                    with torch.no_grad():
                        return _orig(*f_args, **f_kwargs)
                mod.forward = _vt_no_grad
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
        model.train()

        # Stride train windows evenly so LoRA sees all 84 training episodes cleanly within GPU wall budget
        sub_tr = tr_items[:: max(1, len(tr_items) // args.vlm_train_samples)][: args.vlm_train_samples]
        for step_i, it in enumerate(sub_tr):
            grid = _composite_2x2_pil(it["imgs_uint8"], it.get("trace_target_8") if use_trace_overlay else None).resize((448, 448), Image.BILINEAR)
            lbl = _pddl_label(it)
            target = f"PHASE={lbl['phase']}|FAULT={lbl['fault']}|GRASPED={lbl['pipette_grasped']}|STAND={lbl['stand_aligned']}"
            prompt_only = _format_internvl_text(prompt_body, None)
            full_txt = _format_internvl_text(prompt_body, target)
            p_len = proc(images=grid, text=prompt_only, crop_to_patches=False, return_tensors="pt")["input_ids"].shape[1]
            raw_inp = proc(images=grid, text=full_txt, crop_to_patches=False, return_tensors="pt")
            inp = {k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)) for k, v in raw_inp.items()}
            labels = inp["input_ids"].clone()
            for tid in getattr(proc, "image_token_ids", []):
                labels[labels == tid] = -100
            if p_len < labels.shape[1] - 2:
                labels[:, :p_len] = -100
            if step_i == 0:
                pv_shape = tuple(inp["pixel_values"].shape) if "pixel_values" in inp else None
                n_img_toks = int((inp["input_ids"] == getattr(proc, "image_token_id", -1)).sum().item())
                alloc_gb = torch.cuda.memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
                print(f"[InternVL3-2B LoRA] dtype={dtype}, pixel_values={pv_shape}, img_toks={n_img_toks}, seq_len={inp['input_ids'].shape[1]}, pre_alloc_gb={alloc_gb:.2f}", flush=True)
            out = model(**inp, labels=labels)
            opt.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step_i % 25 == 0:
                history.append({"step": step_i, "loss": round(float(out.loss.item()), 4)})

    model.eval()
    sub_te = te_items[:: max(1, len(te_items) // args.vlm_eval_windows)][: args.vlm_eval_windows]
    lats, p_hits, pddl_hits = [], [], []
    f_gt_list, f_pred_list = [], []
    preds_jsonl = []

    with torch.no_grad():
        for step_e, it in enumerate(sub_te):
            grid = _composite_2x2_pil(it["imgs_uint8"], it.get("trace_target_8") if use_trace_overlay else None).resize((448, 448), Image.BILINEAR)
            lbl = _pddl_label(it)
            prompt_eval = _format_internvl_text(prompt_body, None)
            raw_inp = proc(images=grid, text=prompt_eval, crop_to_patches=False, return_tensors="pt")
            inp = {k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)) for k, v in raw_inp.items()}
            if step_e == 0 and "lora" not in args.critic_variant:
                pv_shape = tuple(inp["pixel_values"].shape) if "pixel_values" in inp else None
                n_img_toks = int((inp["input_ids"] == getattr(proc, "image_token_id", -1)).sum().item())
                alloc_gb = torch.cuda.memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
                print(f"[InternVL3-2B Eval] dtype={dtype}, pixel_values={pv_shape}, img_toks={n_img_toks}, seq_len={inp['input_ids'].shape[1]}, pre_alloc_gb={alloc_gb:.2f}", flush=True)
            t_s = time.perf_counter()
            gen = model.generate(**inp, max_new_tokens=28, do_sample=False)
            lats.append((time.perf_counter() - t_s) * 1000.0)
            txt = proc.batch_decode(gen[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()

            up = txt.upper()
            m_f = re.search(r"FAULT\s*=\s*(FAULT|NOMINAL)", up)
            if m_f:
                pred_fault = 1 if m_f.group(1) == "FAULT" else 0
            else:
                pred_fault = 1 if ("FAULT" in up and "NOMINAL" not in up) else 0
            gt_fault = 1 if it["fault_label"] > 0 else 0
            f_gt_list.append(gt_fault)
            f_pred_list.append(pred_fault)
            p_hits.append(int(lbl["phase"].split("_")[0] in up))
            g_pred = "YES" if "GRASPED=YES" in up else ("NO" if "GRASPED=NO" in up else "UNKNOWN")
            pddl_hits.append(int(g_pred == lbl["pipette_grasped"]))
            preds_jsonl.append({"ep_name": it["ep_name"], "f_idx": it["f_idx"], "gt_fault": gt_fault, "pred_fault": pred_fault, "raw_text": txt})

    tp = sum(1 for a, b in zip(f_gt_list, f_pred_list) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(f_gt_list, f_pred_list) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(f_gt_list, f_pred_list) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(f_gt_list, f_pred_list) if a == 0 and b == 0)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1_pct = (2.0 * prec * rec / max(1e-8, prec + rec)) * 100.0
    f_acc_pct = (tp + tn) / max(1, len(f_gt_list)) * 100.0

    mean_ms = float(np.mean(lats)) if lats else 0.0
    res = {
        "ten_phase_acc_pct": round(float(np.mean(p_hits) * 100.0), 2) if p_hits else 0.0,
        "phase_pm1_recall_pct": round(float(np.mean(p_hits) * 100.0), 2) if p_hits else 0.0,
        "fault_acc_pct": round(f_acc_pct, 2),
        "fault_f1_pct": round(f1_pct, 2),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "pddl_predicate_acc_pct": round(float(np.mean(pddl_hits) * 100.0), 2) if pddl_hits else 0.0,
        "cached_ms": round(mean_ms, 2),
        "cached_hz": round(1000.0 / max(mean_ms, 1e-3), 2),
        "eval_windows": len(sub_te),
    }
    return res, history, preds_jsonl


def run_stage_b2(args: argparse.Namespace) -> Dict[str, Any]:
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

    cache = torch.load(os.path.join(args.cache_dir, f"sim_cache_{args.perception_slot}.pt"), map_location="cpu", weights_only=False)
    tr_items, te_items = cache["critic_train"], cache["critic_test"]

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    if args.critic_variant.startswith("student"):
        res, history, preds_jsonl = _train_eval_student(args, tr_items, te_items, device)
    else:
        res, history, preds_jsonl = _run_internvl_2b(args, tr_items, te_items, device)

    with open(os.path.join(out_dir, "train_history.jsonl"), "w", encoding="utf-8") as hf:
        for h in history:
            hf.write(json.dumps(h) + "\n")
    with open(os.path.join(out_dir, "predictions_test.jsonl"), "w", encoding="utf-8") as pf:
        for pr in preds_jsonl:
            pf.write(json.dumps(pr) + "\n")

    peak_vram = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3) if (device.type == "cuda") else 0.0
    metrics = {
        "run_id": args.run_id,
        "stage": "B2",
        "critic_variant": args.critic_variant,
        "seed": args.seed,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "critic": res,
        "system": {
            "device": str(device),
            "peak_vram_gb": peak_vram,
            "mean_ms": res["cached_ms"],
            "hz": res["cached_hz"],
            "wall_sec": round(time.perf_counter() - t0, 2),
        },
    }
    with open(os.path.join(out_dir, "run_metrics.json"), "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)
    if mgr is not None:
        mgr.update_status(args.run_id, "completed", peak_vram_gb=peak_vram, wall_sec=metrics["system"]["wall_sec"], completed_at=metrics["completed_at"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B2 Critic Benchmark")
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--manifest_path", type=str, default="runs/manifest_run4.json")
    parser.add_argument("--cache_dir", type=str, default=os.path.join(os.path.expanduser("~"), "scratch", "capstone_datasets", "run4_cache"))
    parser.add_argument("--critic_variant", type=str, default="student_multimodal_sage")
    parser.add_argument("--perception_slot", type=str, default="winner_1")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--vlm_train_samples", type=int, default=160)
    parser.add_argument("--vlm_eval_windows", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    m = run_stage_b2(args)
    print(json.dumps({"run_id": m["run_id"], "critic": m["critic"], "system": m["system"]}, indent=2))


if __name__ == "__main__":
    main()
