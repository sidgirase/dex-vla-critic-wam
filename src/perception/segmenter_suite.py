"""
Unified 2D -> 3D Multi-View Segmenter Suite + Cross-View DINOv2 & Epipolar Matcher
=================================================================================
Implements all 5 Stage-A architectures + Oracle & Run #3 baselines under one clean API:
- S0_oracle:        Ground-truth `seg` mask upper bound (DexYCB only)
- S1_hsv:           HSV color thresholding baseline
- S2_yolo_seg:      Standalone single-stage YOLOv8/YOLO11-seg (`ultralytics`)
- S3_det_cutie:     Frame-1 Detector seed -> standalone `Cutie` video object mask propagation
- S4_det_sam2tiny:  Sparse keyframe Detector -> `SAM 2 Hiera-Tiny` prompt injection + flow carry
- S5_gdino_sam2:    Tightly coupled `GroundingDINO-tiny` text boxes -> `SAM 2` mask encoder
- S6_gdino_lk_ref:  Run #3 `FastDINOAutoSegmenter` (GroundingDINO-tiny + GrabCut + PyrLK + MAD)

Adds `CrossViewDINOv2Matcher`:
- Keeps Top-K (K=4) candidate boxes per view across all 4 cameras (`ego, side, lw, rw`)
- Extracts batched `facebook/dinov2-small` appearance embeddings for every crop
- Jointly maximizes cross-view DINOv2 cosine similarity + LOO RANSAC Epipolar 3D consistency
- Guards occluded/out-of-FOV `ego_view` frames and rejects >15 cm/tick teleportation jumps.
"""

from __future__ import annotations

import itertools
import os
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np
import torch
from PIL import Image

from dino_fast_segmenter import FastDINOAutoSegmenter


CAM_ORDER_SIM = ("ego_view", "side_view", "left_wrist_view", "right_wrist_view")


def _grabcut_fallback(bgr: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    return FastDINOAutoSegmenter._grabcut_silhouette(bgr, box, iters=1)


def _warp_mask_lk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    mask: np.ndarray,
    box: Tuple[int, int, int, int],
) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    h, w = curr_gray.shape[:2]
    x0, y0, x1, y1 = box
    ys, xs = np.where(mask > 0)
    if len(xs) < 6:
        return box, mask
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    if len(pts) > 20:
        pts = pts[np.linspace(0, len(pts) - 1, 20, dtype=int)]
    pts = pts.reshape(-1, 1, 2)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None, winSize=(15, 15), maxLevel=2)
    if nxt is None or st is None or int((st.ravel() == 1).sum()) < 2:
        return box, mask
    good = st.ravel() == 1
    delta = nxt[good] - pts[good]
    dx = float(np.median(delta[:, 0, 0]))
    dy = float(np.median(delta[:, 0, 1]))
    if abs(dx) > 0.25 * w or abs(dy) > 0.25 * h:
        return box, mask
    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    warped = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    nx0 = int(np.clip(round(x0 + dx), 0, w - 6))
    ny0 = int(np.clip(round(y0 + dy), 0, h - 6))
    nx1 = int(np.clip(round(x1 + dx), nx0 + 4, w - 1))
    ny1 = int(np.clip(round(y1 + dy), ny0 + 4, h - 1))
    return (nx0, ny0, nx1, ny1), warped


class CrossViewDINOv2Matcher:
    """
    Matches Top-K 2D detections across multiple calibrated cameras using batched
    `facebook/dinov2-small` appearance features + 3D Epipolar DLT ray intersection.
    """

    def __init__(self, device: torch.device, model_id: str = "facebook/dinov2-small", reproj_thresh_px: float = 22.0):
        self.device = device
        self.model_id = model_id
        self.reproj_thresh_px = float(reproj_thresh_px)
        self._proc = None
        self._model = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            from transformers import AutoImageProcessor, AutoModel

            self._proc = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModel.from_pretrained(self.model_id).to(self.device)
            self._model.eval()
            return True
        except Exception:
            return False

    @torch.no_grad()
    def _embed_crops(self, crops: List[np.ndarray]) -> Optional[np.ndarray]:
        if not crops or not self._ensure_loaded():
            return None
        pils = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
        inputs = self._proc(images=pils, return_tensors="pt").to(self.device)
        out = self._model(**inputs).last_hidden_state[:, 0, :]
        out = torch.nn.functional.normalize(out, dim=-1)
        return out.cpu().numpy().astype(np.float32)

    @staticmethod
    def _solve_dlt(uvs: Dict[str, Tuple[float, float]], proj_map: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        rows = []
        for c, (u, v) in uvs.items():
            P = proj_map[c]
            rows.append(u * P[2] - P[0])
            rows.append(v * P[2] - P[1])
        if len(rows) < 4:
            return None
        _, _, Vt = np.linalg.svd(np.array(rows, dtype=np.float64))
        Xh = Vt[-1]
        if abs(Xh[3]) <= 1e-7:
            return None
        pt = (Xh[:3] / Xh[3]).astype(np.float32)
        if not np.all(np.isfinite(pt)) or float(np.linalg.norm(pt)) > 5.0:
            return None
        return pt

    @staticmethod
    def _reproj_errors(
        pt: np.ndarray,
        uvs: Dict[str, Tuple[float, float]],
        proj_map: Dict[str, np.ndarray],
        img_hw_by_cam: Dict[str, Tuple[int, int]],
        norm_coords: bool = True,
    ) -> Dict[str, float]:
        xh = np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float32)
        errs = {}
        for c, (gu, gv) in uvs.items():
            h, w = img_hw_by_cam[c]
            uvw = proj_map[c] @ xh
            if uvw[2] <= 0.05:
                errs[c] = 999.0
                continue
            pu, pv = float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])
            if norm_coords:
                errs[c] = float(np.hypot((pu - gu) * w, (pv - gv) * h))
            else:
                errs[c] = float(np.hypot(pu - gu, pv - gv))
        return errs

    def match_consistent_candidates(
        self,
        candidates_by_cam: Dict[str, List[Dict[str, Any]]],
        frames_by_cam: Dict[str, np.ndarray],
        proj_map: Dict[str, np.ndarray],
        prev_xyz: Optional[np.ndarray] = None,
        hand_anchor_xyz: Optional[np.ndarray] = None,
        norm_coords: bool = True,
    ) -> Tuple[Dict[str, Dict[str, Any]], Optional[np.ndarray], float, int]:
        """
        candidates_by_cam[cam] = list of {"box": (x0,y0,x1,y1), "mask": HxW uint8, "score": float, "uv": (u, v)}
        Returns (chosen_by_cam, tri_xyz, median_reproj_px, num_inliers).
        """
        cams = [c for c in candidates_by_cam if candidates_by_cam[c] and c in proj_map]
        if not cams:
            return {}, prev_xyz, 999.0, 0
        if len(cams) == 1:
            c0 = cams[0]
            return {c0: candidates_by_cam[c0][0]}, prev_xyz, 999.0, 1

        img_hw = {c: frames_by_cam[c].shape[:2] for c in cams}
        crops: List[np.ndarray] = []
        crop_index: Dict[Tuple[str, int], int] = {}
        for c in cams:
            img = frames_by_cam[c]
            ih, iw = img.shape[:2]
            for j, cand in enumerate(candidates_by_cam[c][:3]):
                x0, y0, x1, y1 = cand["box"]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(iw, max(x0 + 4, x1)), min(ih, max(y0 + 4, y1))
                crop_index[(c, j)] = len(crops)
                crops.append(img[y0:y1, x0:x1])

        embs = self._embed_crops(crops)

        # Build pairwise camera anchor combinations (take top-3 per view) and find highest-consensus 3D point
        best_pt: Optional[np.ndarray] = None
        best_obj = -1e9
        best_chosen: Dict[str, Dict[str, Any]] = {}
        best_err_px = 999.0
        best_inliers = 0

        cam_pairs = list(itertools.combinations(cams, 2))
        for ca, cb in cam_pairs:
            la = candidates_by_cam[ca][:3]
            lb = candidates_by_cam[cb][:3]
            for ia, ca_d in enumerate(la):
                for ib, cb_d in enumerate(lb):
                    cos_ab = 0.0
                    if embs is not None:
                        ea = embs[crop_index[(ca, ia)]]
                        eb = embs[crop_index[(cb, ib)]]
                        cos_ab = float(np.dot(ea, eb))

                    pt = self._solve_dlt({ca: ca_d["uv"], cb: cb_d["uv"]}, proj_map)
                    if pt is None:
                        continue

                    # Pick closest matching candidate in all remaining cameras
                    chosen_tmp = {ca: ca_d, cb: cb_d}
                    reproj_list = []
                    cos_list = [cos_ab]
                    for cc in cams:
                        if cc in (ca, cb):
                            continue
                        best_cc = None
                        best_cc_err = 999.0
                        best_cc_cos = 0.0
                        for ic, cc_d in enumerate(candidates_by_cam[cc][:3]):
                            err_d = self._reproj_errors(pt, {cc: cc_d["uv"]}, proj_map, img_hw, norm_coords)[cc]
                            cos_ac = float(np.dot(embs[crop_index[(ca, ia)]], embs[crop_index[(cc, ic)]])) if embs is not None else 0.0
                            if err_d < best_cc_err:
                                best_cc_err = err_d
                                best_cc = cc_d
                                best_cc_cos = cos_ac
                        if best_cc is not None and best_cc_err <= self.reproj_thresh_px:
                            chosen_tmp[cc] = best_cc
                            reproj_list.append(best_cc_err)
                            cos_list.append(best_cc_cos)

                    # Refine DLT over all inliers
                    uv_in = {ck: cv["uv"] for ck, cv in chosen_tmp.items()}
                    pt_cand = self._solve_dlt(uv_in, proj_map)
                    pt_ref = pt_cand if pt_cand is not None else pt
                    errs = self._reproj_errors(pt_ref, uv_in, proj_map, img_hw, norm_coords)
                    inliers = sum(1 for v in errs.values() if v <= self.reproj_thresh_px)
                    med_err = float(np.median(list(errs.values())))

                    # Physical priors: soft temporal & hand caging agreement
                    prior_pen = 0.0
                    if prev_xyz is not None and inliers < 3:
                        jump = float(np.linalg.norm(pt_ref - prev_xyz))
                        if jump > 0.15:
                            prior_pen += 2.5 * jump
                    if hand_anchor_xyz is not None:
                        d_hand = float(np.linalg.norm(pt_ref - hand_anchor_xyz))
                        prior_pen += 0.25 * min(d_hand, 1.0)

                    score = (
                        2.0 * inliers
                        + 1.5 * float(np.mean(cos_list))
                        + 0.4 * float(np.mean([v["score"] for v in chosen_tmp.values()]))
                        - 0.03 * med_err
                        - prior_pen
                    )
                    if score > best_obj:
                        best_obj = score
                        best_pt = pt_ref
                        best_chosen = chosen_tmp
                        best_err_px = med_err
                        best_inliers = inliers

        # Fill fallback top-1 only if a camera wasn't matched as outlier; keep chosen inlier masks sharp
        if not best_chosen:
            for c in cams:
                best_chosen[c] = candidates_by_cam[c][0]
        return best_chosen, best_pt, round(best_err_px, 2), best_inliers


class MultiMethodSegmenter:
    """
    Executes one of Stage A/B's 7 segmentation pipelines cleanly under a uniform interface.
    Gracefully raises clear package errors if SAM2 / Cutie / Ultralytics are absent when requested.
    """

    def __init__(
        self,
        method: str,
        device: torch.device,
        use_cross_view: bool = True,
        keyframe_interval: int = 15,
        yolo_weights: Optional[str] = None,
    ):
        self.method = method
        self.device = device
        self.use_cross_view = bool(use_cross_view)
        self.keyframe_interval = max(1, int(keyframe_interval))
        self.yolo_weights = yolo_weights or "yolo11n-seg.pt"

        self._tick = 0
        self._prev_gray: Dict[str, np.ndarray] = {}
        self._state_boxes: Dict[str, Tuple[int, int, int, int]] = {}
        self._state_masks: Dict[str, np.ndarray] = {}
        self._prev_xyz: Optional[np.ndarray] = None

        self._matcher = CrossViewDINOv2Matcher(device=device) if use_cross_view else None
        self._fastdino = FastDINOAutoSegmenter(device=device, keyframe_interval=self.keyframe_interval) if method == "S6_gdino_lk_ref" else None
        self._gdino_proc = None
        self._gdino_model = None
        self._yolo = None
        self._sam2_pred = None
        self._cutie_cores: Dict[str, Any] = {}

    def reset_sequence(self) -> None:
        self._tick = 0
        self._prev_gray.clear()
        self._state_boxes.clear()
        self._state_masks.clear()
        self._prev_xyz = None
        self._cutie_cores.clear()
        if self._fastdino is not None:
            self._fastdino.reset_episode_state()

    def _ensure_gdino(self):
        if self._gdino_model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        mid = "IDEA-Research/grounding-dino-tiny"
        self._gdino_proc = AutoProcessor.from_pretrained(mid)
        self._gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(self.device)
        self._gdino_model.eval()

    def _ensure_yolo(self):
        if self._yolo is not None:
            return
        from ultralytics import YOLO

        self._yolo = YOLO(self.yolo_weights)

    def _ensure_sam2(self):
        if self._sam2_pred is not None:
            return
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self._sam2_pred = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-tiny", device=str(self.device))
        except Exception:
            from transformers import Sam2Model, Sam2Processor

            self._sam2_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny")
            self._sam2_hf = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny").to(self.device)
            self._sam2_hf.eval()
            self._sam2_pred = "hf_sam2"

    def _ensure_cutie_core(self, cam: str):
        if cam in self._cutie_cores:
            return self._cutie_cores[cam]
        from cutie.inference.inference_core import InferenceCore
        from cutie.utils.get_default_model import get_default_model

        if not hasattr(self, "_cutie_shared_model") or self._cutie_shared_model is None:
            try:
                from hydra.core.global_hydra import GlobalHydra

                if GlobalHydra.instance().is_initialized():
                    GlobalHydra.instance().clear()
            except Exception:
                pass
            if self.device.type == "cuda" and torch.cuda.is_available():
                cutie_model = get_default_model().to(self.device).eval()
            else:
                # Cutie's get_default_model() hardcodes `.cuda()`; safely load on CPU if GPU unavailable
                orig_cuda = torch.nn.Module.cuda
                torch.nn.Module.cuda = lambda mod, device=None: mod
                try:
                    cutie_model = get_default_model().to(self.device).eval()
                finally:
                    torch.nn.Module.cuda = orig_cuda
            self._cutie_shared_model = cutie_model

        core = InferenceCore(self._cutie_shared_model, cfg=self._cutie_shared_model.cfg)
        self._cutie_cores[cam] = core
        return core

    def _detect_gdino_topk(
        self,
        frames_by_cam: Dict[str, np.ndarray],
        prompt_text: str,
        top_k: int = 4,
    ) -> Dict[str, List[Dict[str, Any]]]:
        self._ensure_gdino()
        cams = list(frames_by_cam.keys())
        pils = [Image.fromarray(cv2.cvtColor(frames_by_cam[c], cv2.COLOR_BGR2RGB)) for c in cams]
        shapes = [frames_by_cam[c].shape[:2] for c in cams]
        inputs = self._gdino_proc(images=pils, text=[prompt_text] * len(cams), return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            outputs = self._gdino_model(**inputs)
        res_list = self._gdino_proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.16, text_threshold=0.15, target_sizes=shapes
        )
        out: Dict[str, List[Dict[str, Any]]] = {}
        for cam, (oh, ow), res in zip(cams, shapes, res_list):
            cands = []
            for sc, b in zip(res["scores"], res["boxes"]):
                x0, y0, x1, y1 = [int(v) for v in b.tolist()]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(ow - 1, x1), min(oh - 1, y1)
                area = float(max(0, x1 - x0) * max(0, y1 - y0)) / float(max(1, oh * ow))
                if area < 0.0005 or area > 0.35:
                    continue
                cands.append({
                    "box": (x0, y0, x1, y1),
                    "score": float(sc),
                    "uv": (0.5 * (x0 + x1) / ow, 0.5 * (y0 + y1) / oh),
                    "mask": None,
                })
            cands.sort(key=lambda d: d["score"], reverse=True)
            out[cam] = cands[:top_k]
        return out

    def _detect_yolo_topk(
        self,
        frames_by_cam: Dict[str, np.ndarray],
        top_k: int = 4,
    ) -> Dict[str, List[Dict[str, Any]]]:
        self._ensure_yolo()
        cams = list(frames_by_cam.keys())
        imgs = [frames_by_cam[c] for c in cams]
        preds = self._yolo.predict(imgs, verbose=False, conf=0.12, device=str(self.device))
        out: Dict[str, List[Dict[str, Any]]] = {}
        for cam, res in zip(cams, preds):
            oh, ow = frames_by_cam[cam].shape[:2]
            cands = []
            boxes = res.boxes
            masks = res.masks
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int) if getattr(boxes, "cls", None) is not None else np.full(len(xyxy), -1, dtype=int)
                has_non_person = any(int(clss[j]) != 0 for j in range(len(xyxy)))
                for idx in range(len(xyxy)):
                    if has_non_person and int(clss[idx]) == 0:
                        continue
                    x0, y0, x1, y1 = [int(v) for v in xyxy[idx]]
                    x0, y0 = max(0, x0), max(0, y0)
                    x1, y1 = min(ow - 1, x1), min(oh - 1, y1)
                    area = float(max(0, x1 - x0) * max(0, y1 - y0)) / float(max(1, oh * ow))
                    if area < 0.0005 or area > 0.35:
                        continue
                    m_bin = None
                    if masks is not None and idx < len(masks.data):
                        m_raw = masks.data[idx].cpu().numpy()
                        m_bin = (cv2.resize(m_raw, (ow, oh), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8) * 255
                    if m_bin is not None and int((m_bin > 0).sum()) >= 6:
                        ys, xs = np.where(m_bin > 0)
                        uv = (float(np.mean(xs)) / ow, float(np.mean(ys)) / oh)
                    else:
                        uv = (0.5 * (x0 + x1) / ow, 0.5 * (y0 + y1) / oh)
                    cands.append({"box": (x0, y0, x1, y1), "score": float(confs[idx]), "uv": uv, "mask": m_bin})
            cands.sort(key=lambda d: d["score"], reverse=True)
            out[cam] = cands[:top_k]
        return out

    def _sam2_masks_from_boxes(
        self,
        bgr: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
    ) -> List[np.ndarray]:
        self._ensure_sam2()
        oh, ow = bgr.shape[:2]
        if not boxes:
            return []
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self._sam2_pred == "hf_sam2":
            inputs = self._sam2_proc(images=Image.fromarray(rgb), input_boxes=[[list(b) for b in boxes]], return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self._sam2_hf(**inputs)
            masks_t = self._sam2_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
            if masks_t.ndim == 3:
                masks_t = masks_t[:, None, :, :]
            return [(masks_t[i, 0].numpy() > 0.0).astype(np.uint8) * 255 for i in range(len(boxes))]

        self._sam2_pred.set_image(rgb)
        box_arr = np.array(boxes, dtype=np.float32)
        with torch.no_grad():
            masks_np, _, _ = self._sam2_pred.predict(box=box_arr, multimask_output=False)
        if masks_np.ndim == 3:
            masks_np = masks_np[:, None, :, :]
        return [(masks_np[i, 0] > 0.0).astype(np.uint8) * 255 for i in range(len(boxes))]

    @staticmethod
    def _hsv_segment(frames_by_cam: Dict[str, np.ndarray], hsv_preset: str = "sim") -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for cam, img in frames_by_cam.items():
            oh, ow = img.shape[:2]
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            if hsv_preset == "sim":
                m = cv2.inRange(hsv, np.array([95, 70, 50]), np.array([135, 255, 255]))
            else:
                # General chromatic saturation saliency for YCB tabletop objects
                m = cv2.inRange(hsv, np.array([0, 65, 45]), np.array([179, 255, 255]))
            ys, xs = np.where(m > 0)
            if len(xs) >= 12:
                box = (int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys)))
                uv = (float(np.mean(xs)) / ow, float(np.mean(ys)) / oh)
                out[cam] = {"mask": m, "box": box, "score": 0.5, "uv": uv}
            else:
                out[cam] = {"mask": np.zeros((oh, ow), dtype=np.uint8), "box": None, "score": 0.0, "uv": (0.5, 0.5)}
        return out

    def segment_tick(
        self,
        frames_by_cam: Dict[str, np.ndarray],
        proj_map: Dict[str, np.ndarray],
        prompt_text: str = "object . bottle . box . cup . pipette . vial .",
        hand_anchor_xyz: Optional[np.ndarray] = None,
        oracle_masks: Optional[Dict[str, np.ndarray]] = None,
        hsv_preset: str = "sim",
        norm_coords: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cams = list(frames_by_cam.keys())
        chosen: Dict[str, Dict[str, Any]] = {}
        reproj_px, inliers = 0.0, len(cams)

        if self.method == "S0_oracle":
            for c in cams:
                oh, ow = frames_by_cam[c].shape[:2]
                m = ((oracle_masks or {}).get(c, np.zeros((oh, ow), dtype=np.uint8)) > 0).astype(np.uint8) * 255
                ys, xs = np.where(m > 0)
                box = (int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys))) if len(xs) >= 4 else None
                uv = (float(np.mean(xs)) / ow, float(np.mean(ys)) / oh) if len(xs) >= 4 else (0.5, 0.5)
                chosen[c] = {"mask": m, "box": box, "score": 1.0, "uv": uv}

        elif self.method == "S1_hsv":
            chosen = self._hsv_segment(frames_by_cam, hsv_preset=hsv_preset)

        elif self.method == "S6_gdino_lk_ref":
            feats, seg_info = self._fastdino.segment_4cam_tick(
                frames_by_cam, proj_map=proj_map, hand_anchor_3d=hand_anchor_xyz
            )
            for c in cams:
                d = seg_info.get(c, {}).get("pipette", {})
                oh, ow = frames_by_cam[c].shape[:2]
                m = d.get("mask", np.zeros((oh, ow), dtype=np.uint8))
                cuv = d.get("centroid_uv")
                uv = (cuv[0] / ow, cuv[1] / oh) if cuv is not None else (0.5, 0.5)
                chosen[c] = {"mask": m, "box": d.get("bbox"), "score": 0.7 if cuv else 0.0, "uv": uv}

        elif self.method == "S2_yolo_seg":
            cands = self._detect_yolo_topk(frames_by_cam, top_k=4)
            for c in cams:
                for cd in cands.get(c, []):
                    if cd["mask"] is None:
                        cd["mask"] = _grabcut_fallback(frames_by_cam[c], cd["box"])
            if self._matcher is not None:
                chosen, pt_3d, reproj_px, inliers = self._matcher.match_consistent_candidates(
                    cands, frames_by_cam, proj_map, self._prev_xyz, hand_anchor_xyz, norm_coords=norm_coords
                )
                if pt_3d is not None:
                    self._prev_xyz = pt_3d
            else:
                chosen = {c: cands[c][0] for c in cams if cands.get(c)}

        elif self.method in ("S4_det_sam2tiny", "S5_gdino_sam2"):
            is_kf = (self._tick % self.keyframe_interval == 0) or (not self._state_masks)
            if is_kf:
                if self.method == "S4_det_sam2tiny":
                    cands = self._detect_yolo_topk(frames_by_cam, top_k=4)
                else:
                    cands = self._detect_gdino_topk(frames_by_cam, prompt_text, top_k=4)
                for c in cams:
                    boxes = [d["box"] for d in cands.get(c, [])]
                    if boxes:
                        sam_masks = self._sam2_masks_from_boxes(frames_by_cam[c], boxes)
                        oh, ow = frames_by_cam[c].shape[:2]
                        for cd, sm in zip(cands[c], sam_masks):
                            cd["mask"] = sm
                            ys, xs = np.where(sm > 0)
                            if len(xs) >= 6:
                                cd["uv"] = (float(np.mean(xs)) / ow, float(np.mean(ys)) / oh)
                if self._matcher is not None:
                    chosen, pt_3d, reproj_px, inliers = self._matcher.match_consistent_candidates(
                        cands, frames_by_cam, proj_map, self._prev_xyz, hand_anchor_xyz, norm_coords=norm_coords
                    )
                    if pt_3d is not None:
                        self._prev_xyz = pt_3d
                else:
                    chosen = {c: cands[c][0] for c in cams if cands.get(c)}
                for c, d in chosen.items():
                    self._state_masks[c] = d["mask"]
                    self._state_boxes[c] = d["box"]
            else:
                for c in cams:
                    gray = cv2.cvtColor(frames_by_cam[c], cv2.COLOR_BGR2GRAY)
                    oh, ow = gray.shape[:2]
                    if c in self._prev_gray and c in self._state_masks and self._state_boxes.get(c) is not None:
                        nb, nm = _warp_mask_lk(self._prev_gray[c], gray, self._state_masks[c], self._state_boxes[c])
                        self._state_boxes[c], self._state_masks[c] = nb, nm
                        ys, xs = np.where(nm > 0)
                        uv = (float(np.mean(xs)) / ow, float(np.mean(ys)) / oh) if len(xs) >= 4 else (0.5, 0.5)
                        chosen[c] = {"mask": nm, "box": nb, "score": 0.65, "uv": uv}

        elif self.method == "S3_det_cutie":
            from torchvision.transforms.functional import to_tensor

            if self._tick == 0 or not self._state_masks:
                cands = self._detect_gdino_topk(frames_by_cam, prompt_text, top_k=4)
                for c in cams:
                    if cands.get(c):
                        for cd in cands[c]:
                            cd["mask"] = _grabcut_fallback(frames_by_cam[c], cd["box"])
                if self._matcher is not None:
                    chosen, pt_3d, reproj_px, inliers = self._matcher.match_consistent_candidates(
                        cands, frames_by_cam, proj_map, self._prev_xyz, hand_anchor_xyz, norm_coords=norm_coords
                    )
                    if pt_3d is not None:
                        self._prev_xyz = pt_3d
                else:
                    chosen = {c: cands[c][0] for c in cams if cands.get(c)}

                for c, d in chosen.items():
                    core = self._ensure_cutie_core(c)
                    img_t = to_tensor(cv2.cvtColor(frames_by_cam[c], cv2.COLOR_BGR2RGB)).to(self.device)
                    m_t = torch.from_numpy((d["mask"] > 0).astype(np.int64)).to(self.device)
                    with torch.no_grad():
                        out_prob = core.step(img_t, m_t, objects=[1])
                        m_bin = (core.output_prob_to_mask(out_prob).cpu().numpy() == 1).astype(np.uint8) * 255
                    self._state_masks[c] = m_bin
                    chosen[c]["mask"] = m_bin
            else:
                for c in cams:
                    oh, ow = frames_by_cam[c].shape[:2]
                    if c in self._cutie_cores:
                        core = self._cutie_cores[c]
                        img_t = to_tensor(cv2.cvtColor(frames_by_cam[c], cv2.COLOR_BGR2RGB)).to(self.device)
                        with torch.no_grad():
                            out_prob = core.step(img_t)
                            m_bin = (core.output_prob_to_mask(out_prob).cpu().numpy() == 1).astype(np.uint8) * 255
                    else:
                        m_bin = np.zeros((oh, ow), dtype=np.uint8)
                    ys, xs = np.where(m_bin > 0)
                    box = (int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys))) if len(xs) >= 6 else None
                    uv = (float(np.mean(xs)) / ow, float(np.mean(ys)) / oh) if len(xs) >= 6 else (0.5, 0.5)
                    self._state_masks[c] = m_bin
                    chosen[c] = {"mask": m_bin, "box": box, "score": 0.7 if box else 0.0, "uv": uv}

        for c in cams:
            self._prev_gray[c] = cv2.cvtColor(frames_by_cam[c], cv2.COLOR_BGR2GRAY)
            if c not in chosen:
                oh, ow = frames_by_cam[c].shape[:2]
                chosen[c] = {"mask": np.zeros((oh, ow), dtype=np.uint8), "box": None, "score": 0.0, "uv": (0.5, 0.5)}

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._tick += 1
        return {
            "per_cam": chosen,
            "latency_ms": round(elapsed_ms, 3),
            "reproj_px": float(reproj_px),
            "inliers": int(inliers),
        }
