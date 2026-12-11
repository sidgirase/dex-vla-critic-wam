"""
Run #4 Resumable Experiment Manifest & 20-Parallel PACE SLURM Queue Manager
==========================================================================
Adapted from `VLM/final_project/LaneB/vlm_placement/utils/manifest.py`, extended with:
- Multi-stage dependency support (Stage 0 -> Stage A DexYCB -> Stage B0 Sim Cache -> Stage B1/B2 20-Parallel -> Stage B3 Aggregate)
- Pause / Resume (`runs/PAUSE` sentinel + SLURM PD cancellation/re-queue)
- Stage A Top-2 automatic winner selection (`runs/stage_a_winners.json`)
- Deterministic 65%/35% split provenance and exhaustive metrics aggregation
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import subprocess
import time
from typing import Any, Dict, List, Optional

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None


STAGE_A_SPECS: List[Dict[str, Any]] = [
    {"run_id": "sa_01_s0_oracle", "method": "S0_oracle", "label": "Oracle GT seg", "cross_view": False},
    {"run_id": "sa_02_s1_hsv", "method": "S1_hsv", "label": "HSV Color Rules", "cross_view": False},
    {"run_id": "sa_03_s2_yolo_seg", "method": "S2_yolo_seg", "label": "YOLOv8/11-seg Standalone", "cross_view": True},
    {"run_id": "sa_04_s3_det_cutie", "method": "S3_det_cutie", "label": "Detector + Cutie Frame-1 Prop", "cross_view": True},
    {"run_id": "sa_05_s4_det_sam2tiny", "method": "S4_det_sam2tiny", "label": "Detector + SAM 2 Tiny Prompt", "cross_view": True},
    {"run_id": "sa_06_s5_gdino_sam2", "method": "S5_gdino_sam2", "label": "GroundingDINO + SAM 2", "cross_view": True},
    {"run_id": "sa_07_s6_gdino_lk_ref", "method": "S6_gdino_lk_ref", "label": "Run #3 FastDINOv1 + PyrLK Ref", "cross_view": True},
]


def build_stage_b1_grid() -> List[Dict[str, Any]]:
    """Builds Stage B1 World Model grid: 4 Horizons x 3 Archs x 3 Data Sources + Robustness/PDDL sweeps."""
    runs: List[Dict[str, Any]] = []
    idx = 1
    horizons = [0.1, 0.5, 2.0, 5.0]
    archs = ["point_transformer", "dpinet_gaussian", "dpinet_uniform_edge"]
    sources = ["dexycb_human_only", "vegawuji_robot_only", "cotrained_1to1"]

    for h in horizons:
        for arch in archs:
            for src in sources:
                h_tag = f"{int(round(h * 10)):02d}ds"
                run_id = f"sb1_{idx:03d}_{arch}_{src}_h{h_tag}"
                runs.append({
                    "run_id": run_id,
                    "stage": "B1",
                    "index": idx,
                    "horizon_sec": h,
                    "arch": arch,
                    "data_source": src,
                    "perception_slot": "winner_1",
                    "use_cross_view": True,
                    "noise_mm": 0.0,
                    "radius_cm": 12.0,
                    "seed": 42,
                    "wall_time": "01:00:00" if h >= 5.0 else "00:35:00",
                    "status": "pending",
                    "output_dir": f"runs/{run_id}",
                    "peak_vram_gb": None,
                    "wall_sec": None,
                    "completed_at": None,
                    "error_message": None,
                })
                idx += 1

    # Extra Perception-Front-End Transfer + Actuator Noise + Radius Sweeps on primary horizons
    extra_sweeps = [
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "winner_2", "use_cross_view": True, "noise_mm": 0.0, "radius_cm": 12.0, "tag": "perc_winner2_h05"},
        {"horizon_sec": 2.0, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "winner_2", "use_cross_view": True, "noise_mm": 0.0, "radius_cm": 12.0, "tag": "perc_winner2_h20"},
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "winner_1", "use_cross_view": False, "noise_mm": 0.0, "radius_cm": 12.0, "tag": "abl_nocrossview_h05"},
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "top1_dinov1_ref", "use_cross_view": False, "noise_mm": 0.0, "radius_cm": 12.0, "tag": "perc_run3ref_h05"},
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "hsv_ref", "use_cross_view": False, "noise_mm": 0.0, "radius_cm": 12.0, "tag": "perc_hsvref_h05"},
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "winner_1", "use_cross_view": True, "noise_mm": 5.0, "radius_cm": 12.0, "tag": "noise_5mm_h05"},
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "winner_1", "use_cross_view": True, "noise_mm": 10.0, "radius_cm": 12.0, "tag": "noise_10mm_h05"},
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "winner_1", "use_cross_view": True, "noise_mm": 20.0, "radius_cm": 12.0, "tag": "noise_20mm_h05"},
        {"horizon_sec": 0.5, "arch": "dpinet_gaussian", "data_source": "cotrained_1to1", "perception_slot": "winner_1", "use_cross_view": True, "noise_mm": 0.0, "radius_cm": 7.5, "tag": "radius_75mm_h05"},
    ]
    for sp in extra_sweeps:
        run_id = f"sb1_{idx:03d}_{sp['tag']}"
        runs.append({
            "run_id": run_id,
            "stage": "B1",
            "index": idx,
            "horizon_sec": sp["horizon_sec"],
            "arch": sp["arch"],
            "data_source": sp["data_source"],
            "perception_slot": sp["perception_slot"],
            "use_cross_view": sp["use_cross_view"],
            "noise_mm": sp["noise_mm"],
            "radius_cm": sp["radius_cm"],
            "seed": 42,
            "wall_time": "00:35:00",
            "status": "pending",
            "output_dir": f"runs/{run_id}",
            "peak_vram_gb": None,
            "wall_sec": None,
            "completed_at": None,
            "error_message": None,
        })
        idx += 1
    return runs


def build_stage_b2_grid() -> List[Dict[str, Any]]:
    """Builds Stage B2 Critic grid: Fast 397K Student ablations (multi-seed) + InternVL3-2B Zero-Shot & LoRA."""
    runs: List[Dict[str, Any]] = []
    idx = 1
    student_variants = [
        ("student_multimodal_sage", 42),
        ("student_multimodal_sage", 43),
        ("student_multimodal_sage", 44),
        ("student_vision_only", 42),
        ("student_no_sage", 42),
        ("student_cache_ablation", 42),
        ("student_no_seetrace_loss", 42),
        ("student_no_perceiver_raw_patches", 42),
        ("student_seetrace_no_valid_gate", 42),
    ]
    for variant, seed in student_variants:
        run_id = f"sb2_{idx:03d}_{variant}_s{seed}"
        runs.append({
            "run_id": run_id,
            "stage": "B2",
            "index": idx,
            "critic_variant": variant,
            "seed": seed,
            "perception_slot": "winner_1",
            "wall_time": "00:30:00",
            "status": "pending",
            "output_dir": f"runs/{run_id}",
            "peak_vram_gb": None,
            "wall_sec": None,
            "completed_at": None,
            "error_message": None,
        })
        idx += 1

    for vlm_variant in (
        "internvl3_2b_zero_shot",
        "internvl3_2b_seetrace_overlay",
        "internvl3_2b_lora_pddl",
        "internvl3_2b_lora_seetrace_pddl",
    ):
        run_id = f"sb2_{idx:03d}_{vlm_variant}_s42"
        runs.append({
            "run_id": run_id,
            "stage": "B2",
            "index": idx,
            "critic_variant": vlm_variant,
            "seed": 42,
            "perception_slot": "winner_1",
            "wall_time": "01:30:00",
            "status": "pending",
            "output_dir": f"runs/{run_id}",
            "peak_vram_gb": None,
            "wall_sec": None,
            "completed_at": None,
            "error_message": None,
        })
        idx += 1
    return runs


class ManifestManagerRun4:
    """Atomic, resumable manifest manager tracking Stage A & Stage B parallel grids on PACE."""

    def __init__(self, manifest_path: str = "runs/manifest_run4.json"):
        self.manifest_path = manifest_path
        self.runs: List[Dict[str, Any]] = []

    @property
    def runs_root(self) -> str:
        return os.path.dirname(os.path.abspath(self.manifest_path))

    @property
    def pause_flag_path(self) -> str:
        return os.path.join(self.runs_root, "PAUSE")

    def is_paused(self) -> bool:
        return os.path.exists(self.pause_flag_path)

    def set_paused(self, paused: bool) -> None:
        os.makedirs(self.runs_root, exist_ok=True)
        if paused:
            with open(self.pause_flag_path, "w", encoding="utf-8") as f:
                f.write(f"PAUSED_AT={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        elif os.path.exists(self.pause_flag_path):
            os.remove(self.pause_flag_path)

    def initialize_if_missing(self) -> None:
        if not os.path.exists(self.manifest_path):
            grid: List[Dict[str, Any]] = []
            for idx, sp in enumerate(STAGE_A_SPECS, start=1):
                grid.append({
                    "run_id": sp["run_id"],
                    "stage": "A",
                    "index": idx,
                    "method": sp["method"],
                    "label": sp["label"],
                    "cross_view": sp["cross_view"],
                    "wall_time": "00:45:00",
                    "status": "pending",
                    "output_dir": f"runs/{sp['run_id']}",
                    "peak_vram_gb": None,
                    "wall_sec": None,
                    "completed_at": None,
                    "error_message": None,
                })
            grid.extend(build_stage_b1_grid())
            grid.extend(build_stage_b2_grid())
            self.runs = grid
            self.save()
        else:
            self.load()

    def load(self) -> None:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.runs = json.load(f)

    def save(self) -> None:
        os.makedirs(self.runs_root, exist_ok=True)
        tmp_path = f"{self.manifest_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.runs, f, indent=2)
        os.replace(tmp_path, self.manifest_path)

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        for r in self.runs:
            if r["run_id"] == run_id:
                return r
        return None

    @staticmethod
    def get_active_slurm_jobs() -> set:
        active = set()
        user = os.environ.get("USER", "")
        if not user:
            return active
        try:
            res = subprocess.run(
                ["squeue", "-u", user, "-h", "-o", "%j %A %i"],
                capture_output=True, text=True, timeout=4,
            )
            for line in res.stdout.strip().splitlines():
                for tok in line.strip().split():
                    if tok:
                        active.add(tok)
        except Exception:
            pass
        return active

    @contextmanager
    def _locked(self):
        os.makedirs(self.runs_root, exist_ok=True)
        lock_path = f"{self.manifest_path}.lock"
        with open(lock_path, "a+", encoding="utf-8") as lf:
            if _fcntl is not None:
                _fcntl.flock(lf.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                if _fcntl is not None:
                    _fcntl.flock(lf.fileno(), _fcntl.LOCK_UN)

    def sync_from_disk(self) -> None:
        with self._locked():
            if os.path.exists(self.manifest_path):
                self.load()
            active_slurm = self.get_active_slurm_jobs()
            updated = False
            for r in self.runs:
                run_id = r["run_id"]
                metrics_file = os.path.join(self.runs_root, run_id, "run_metrics.json")
                if os.path.exists(metrics_file):
                    try:
                        with open(metrics_file, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        sys_m = data.get("system", {})
                        if r["status"] != "completed":
                            r["status"] = "completed"
                            r["peak_vram_gb"] = sys_m.get("peak_vram_gb")
                            r["wall_sec"] = sys_m.get("wall_sec")
                            r["completed_at"] = data.get("completed_at")
                            r.pop("worker_tag", None)
                            updated = True
                    except Exception:
                        pass
                elif r["status"] != "completed":
                    wtag = r.get("worker_tag")
                    is_active = (run_id in active_slurm) or (bool(wtag) and wtag in active_slurm)
                    if is_active:
                        if r["status"] != "running":
                            r["status"] = "running"
                            updated = True
                    elif r["status"] == "running":
                        r["status"] = "pending"
                        r.pop("worker_tag", None)
                        updated = True
            if updated:
                self.save()

    @staticmethod
    def _lpt_priority(r: Dict[str, Any]) -> tuple:
        """Schedule slowest jobs first (InternVL3-2B, 5.0s WM, 2.0s WM) to minimize tail latency."""
        st = r.get("stage", "")
        var = r.get("critic_variant", "")
        if st == "B2" and "internvl" in var:
            return (0, r.get("index", 0))
        if st == "B1" and float(r.get("horizon_sec", 0.0)) >= 5.0:
            return (1, r.get("index", 0))
        if st == "B1" and float(r.get("horizon_sec", 0.0)) >= 2.0:
            return (2, r.get("index", 0))
        if st == "B1":
            return (3, r.get("index", 0))
        return (4, r.get("index", 0))

    def claim_next_pending(
        self,
        stages: tuple = ("B1", "B2"),
        worker_tag: str = "",
        include_failed: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Atomically claims the next pending run across `stages` under flock."""
        with self._locked():
            if os.path.exists(self.manifest_path):
                self.load()
            allowed = ("pending", "failed") if include_failed else ("pending",)
            candidates = []
            dirty = False
            for r in self.runs:
                if r.get("stage") not in stages:
                    continue
                metrics_file = os.path.join(self.runs_root, r["run_id"], "run_metrics.json")
                if os.path.exists(metrics_file):
                    if r.get("status") != "completed":
                        r["status"] = "completed"
                        r.pop("worker_tag", None)
                        dirty = True
                    continue
                if r.get("status") in allowed:
                    candidates.append(r)
            if not candidates:
                if dirty:
                    self.save()
                return None
            candidates.sort(key=self._lpt_priority)
            chosen = candidates[0]
            chosen["status"] = "running"
            chosen["worker_tag"] = worker_tag
            chosen["error_message"] = None
            self.save()
            return dict(chosen)

    def reset_failed_to_pending(self, stages: Optional[tuple] = None) -> int:
        with self._locked():
            if os.path.exists(self.manifest_path):
                self.load()
            cnt = 0
            for r in self.runs:
                if stages and r.get("stage") not in stages:
                    continue
                if r.get("status") == "failed":
                    r["status"] = "pending"
                    r["error_message"] = None
                    r.pop("worker_tag", None)
                    cnt += 1
            if cnt:
                self.save()
            return cnt

    def update_status(
        self,
        run_id: str,
        status: str,
        peak_vram_gb: Optional[float] = None,
        wall_sec: Optional[float] = None,
        error_message: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> None:
        with self._locked():
            if os.path.exists(self.manifest_path):
                try:
                    self.load()
                except Exception:
                    pass
            r = self.get_run(run_id)
            if r is not None:
                r["status"] = status
                if status in ("completed", "failed"):
                    r.pop("worker_tag", None)
                if peak_vram_gb is not None:
                    r["peak_vram_gb"] = peak_vram_gb
                if wall_sec is not None:
                    r["wall_sec"] = wall_sec
                if error_message is not None:
                    r["error_message"] = error_message
                if completed_at is not None:
                    r["completed_at"] = completed_at
                self.save()

    def get_pending_runs(self, stage: Optional[str] = None, stages: Optional[tuple] = None) -> List[Dict[str, Any]]:
        self.sync_from_disk()
        out = []
        for r in self.runs:
            if stage and r["stage"] != stage:
                continue
            if stages and r["stage"] not in stages:
                continue
            if r["status"] in ("pending", "failed"):
                out.append(r)
        return out

    def select_top2_stage_a(self, out_path: Optional[str] = None) -> Dict[str, Any]:
        """Ranks completed non-oracle Stage A segmenters on DexYCB and exports the Top 2 winners."""
        self.sync_from_disk()
        out_path = out_path or os.path.join(self.runs_root, "stage_a_winners.json")
        candidates: List[Dict[str, Any]] = []
        for r in self.runs:
            if r["stage"] != "A" or r.get("method") == "S0_oracle":
                continue
            mpath = os.path.join(self.runs_root, r["run_id"], "run_metrics.json")
            if not os.path.exists(mpath):
                continue
            with open(mpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            geom = data.get("geometry_3d", {})
            seg2d = data.get("segmentation_2d", {})
            sys_m = data.get("system", {})
            cent_mm = float(geom.get("centroid_rmse_mm", 999.0))
            cd = float(geom.get("cd_x1e3", 99.0))
            miou = float(seg2d.get("miou_pct", 0.0))
            f15 = float(geom.get("f15mm_pct", 0.0))
            hz = float(sys_m.get("hz", 1.0))
            # Composite score (higher is better): rewards 2D mIoU + 3D F@15mm + speed, penalizes 3D RMSE & CD
            score = (0.45 * miou) + (0.45 * f15) - (0.35 * cent_mm) - (4.0 * cd) + min(hz, 60.0) * 0.10
            candidates.append({
                "run_id": r["run_id"],
                "method": r["method"],
                "composite_score": round(score, 3),
                "miou_pct": miou,
                "centroid_rmse_mm": cent_mm,
                "cd_x1e3": cd,
                "f15mm_pct": f15,
                "hz": hz,
            })

        candidates.sort(key=lambda x: x["composite_score"], reverse=True)
        w1 = candidates[0]["method"] if len(candidates) >= 1 else "S5_gdino_sam2"
        w2 = candidates[1]["method"] if len(candidates) >= 2 else "S4_det_sam2tiny"
        payload = {
            "winner_1": w1,
            "winner_2": w2,
            "top1_dinov1_ref": "S6_gdino_lk_ref",
            "hsv_ref": "S1_hsv",
            "ranked_candidates": candidates,
        }
        tmp_out = f"{out_path}.tmp.{os.getpid()}"
        with open(tmp_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_out, out_path)
        return payload

    def render_summary(self) -> str:
        self.sync_from_disk()
        by_stage: Dict[str, Dict[str, int]] = {}
        for r in self.runs:
            st = by_stage.setdefault(r["stage"], {"completed": 0, "running": 0, "pending": 0, "failed": 0})
            st[r["status"]] = st.get(r["status"], 0) + 1

        lines = [
            f"### Run #4 Grid Status (Paused={self.is_paused()})",
            "| Stage | Completed | Running | Pending | Failed | Total |",
            "|---|---|---|---|---|---|",
        ]
        for st_name in ("A", "B1", "B2"):
            c = by_stage.get(st_name, {})
            tot = sum(c.values())
            lines.append(
                f"| Stage {st_name} | {c.get('completed',0)} | {c.get('running',0)} | "
                f"{c.get('pending',0)} | {c.get('failed',0)} | {tot} |"
            )
        return "\n".join(lines)
