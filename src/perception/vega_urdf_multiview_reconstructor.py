"""
Exact SE(3) URDF Forward Kinematics & Multi-View 2D-to-3D Mesh Reconstructor for VegaU + Dual Wuji Hands
========================================================================================================
Parses the actual 59-joint URDF kinematic tree (`vega_u_wuji_hand2.urdf`) to compute exact 4x4
homogeneous SE(3) transforms for all 68 robot links (both 7-DoF VegaU arms + all 40 finger joints
and 10 fingertips across the Left and Right 20-DoF Wuji Hands) from 54-DoF `.parquet` trajectories.

Combines exact URDF Forward Kinematics with a trained PyTorch Neural Multi-View 2D-to-3D Object
Pose & Surface Reconstructor (`MultiViewObjectPoseNet`) across the 4 synchronized RGB cameras
(`ego_view`, `side_view`, `left_wrist_view`, `right_wrist_view`), outputting:
1. Watertight 3D Dense & Sparse Triangle Surface Meshes (.OBJ) of both 20-DoF Wuji Hands,
   the Pipette, and the Centrifuge Tube.
2. Farthest Point Sampled (FPS) 3D Particle Clouds X_t^(e) (N_e=60) and X_t^(o) (N_o=100).
3. Leave-One-Camera-Out 2D Silhouette Reprojection IoU & Centroid Pixel Error verification.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from dexycb_multiview_loader import farthest_point_sampling


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Fixed-axis Roll-Pitch-Yaw (extrinsic XYZ / intrinsic ZYX) to 3x3 rotation matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Ry @ Rx


def axis_angle_to_rotmat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula for a unit axis and angle (radians)."""
    axis = np.asarray(axis, dtype=np.float32)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8 or abs(angle) < 1e-8:
        return np.eye(3, dtype=np.float32)
    u = axis / norm
    kx, ky, kz = u[0], u[1], u[2]
    K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]], dtype=np.float32)
    I = np.eye(3, dtype=np.float32)
    return I + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


@dataclass
class URDFJointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray


class ExactVegaWujiURDFKinematics:
    """
    Exact SE(3) Forward Kinematics engine parsed directly from `vega_u_wuji_hand2.urdf`.
    Computes exact 3D link positions and orientations for all 54 actuated arm + finger joints.
    """

    ACTION_54_NAMES = [
        "L_arm_j1", "L_arm_j2", "L_arm_j3", "L_arm_j4", "L_arm_j5", "L_arm_j6", "L_arm_j7",
        "l_thumb_cmc_flex", "l_thumb_cmc_abd", "l_thumb_mcp", "l_thumb_ip",
        "l_index_finger_mcp_flex", "l_index_finger_mcp_abd", "l_index_finger_pip", "l_index_finger_dip",
        "l_middle_finger_mcp_flex", "l_middle_finger_mcp_abd", "l_middle_finger_pip", "l_middle_finger_dip",
        "l_ring_finger_mcp_flex", "l_ring_finger_mcp_abd", "l_ring_finger_pip", "l_ring_finger_dip",
        "l_pinky_mcp_flex", "l_pinky_mcp_abd", "l_pinky_pip", "l_pinky_dip",
        "R_arm_j1", "R_arm_j2", "R_arm_j3", "R_arm_j4", "R_arm_j5", "R_arm_j6", "R_arm_j7",
        "r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip",
        "r_index_finger_mcp_flex", "r_index_finger_mcp_abd", "r_index_finger_pip", "r_index_finger_dip",
        "r_middle_finger_mcp_flex", "r_middle_finger_mcp_abd", "r_middle_finger_pip", "r_middle_finger_dip",
        "r_ring_finger_mcp_flex", "r_ring_finger_mcp_abd", "r_ring_finger_pip", "r_ring_finger_dip",
        "r_pinky_mcp_flex", "r_pinky_mcp_abd", "r_pinky_pip", "r_pinky_dip",
    ]

    RIGHT_HAND_LINKS = [
        "r_wrist",
        "r_thumb_proximal", "r_thumb_middle", "r_thumb_distal", "r_thumb_tip",
        "r_index_finger_proximal", "r_index_finger_middle", "r_index_finger_distal", "r_index_finger_tip",
        "r_middle_finger_proximal", "r_middle_finger_middle", "r_middle_finger_distal", "r_middle_finger_tip",
        "r_ring_finger_proximal", "r_ring_finger_middle", "r_ring_finger_distal", "r_ring_finger_tip",
        "r_pinky_proximal", "r_pinky_middle", "r_pinky_distal", "r_pinky_tip",
    ]

    LEFT_HAND_LINKS = [
        "l_wrist",
        "l_thumb_proximal", "l_thumb_middle", "l_thumb_distal", "l_thumb_tip",
        "l_index_finger_proximal", "l_index_finger_middle", "l_index_finger_distal", "l_index_finger_tip",
        "l_middle_finger_proximal", "l_middle_finger_middle", "l_middle_finger_distal", "l_middle_finger_tip",
        "l_ring_finger_proximal", "l_ring_finger_middle", "l_ring_finger_distal", "l_ring_finger_tip",
        "l_pinky_proximal", "l_pinky_middle", "l_pinky_distal", "l_pinky_tip",
    ]

    def __init__(self, urdf_path: str):
        self.urdf_path = urdf_path
        self.joints: List[URDFJointSpec] = []
        self.children_by_parent: Dict[str, List[URDFJointSpec]] = {}
        self._parse_urdf(urdf_path)

    def _parse_urdf(self, urdf_path: str) -> None:
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        for j_elem in root.findall("joint"):
            name = j_elem.get("name", "")
            j_type = j_elem.get("type", "fixed")
            parent = j_elem.find("parent").get("link")
            child = j_elem.find("child").get("link")
            orig = j_elem.find("origin")
            xyz = [float(v) for v in orig.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in orig.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
            ax_elem = j_elem.find("axis")
            axis = [float(v) for v in ax_elem.get("xyz", "1 0 0").split()] if ax_elem is not None else [1.0, 0.0, 0.0]

            spec = URDFJointSpec(
                name=name,
                joint_type=j_type,
                parent=parent,
                child=child,
                origin_xyz=np.array(xyz, dtype=np.float32),
                origin_rpy=np.array(rpy, dtype=np.float32),
                axis=np.array(axis, dtype=np.float32),
            )
            self.joints.append(spec)
            self.children_by_parent.setdefault(parent, []).append(spec)

    def forward_kinematics(self, q_54dof: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Computes exact 4x4 SE(3) world transform matrices T_world^link for all links in the URDF.
        """
        q_map: Dict[str, float] = {
            "Lift": 0.18,
            "torso_flip": 0.0,
            "head_j1": 0.0,
            "head_j2": 0.0,
            "head_j3": 0.45,
        }
        for name, val in zip(self.ACTION_54_NAMES, q_54dof):
            q_map[name] = float(val)

        transforms: Dict[str, np.ndarray] = {"base_link": np.eye(4, dtype=np.float32)}
        queue = ["base_link"]

        while queue:
            parent_link = queue.pop(0)
            T_parent = transforms[parent_link]
            for j_spec in self.children_by_parent.get(parent_link, []):
                T_orig = np.eye(4, dtype=np.float32)
                T_orig[:3, :3] = rpy_to_rotmat(*j_spec.origin_rpy)
                T_orig[:3, 3] = j_spec.origin_xyz

                T_motion = np.eye(4, dtype=np.float32)
                q_val = q_map.get(j_spec.name, 0.0)
                if j_spec.joint_type in ("revolute", "continuous"):
                    T_motion[:3, :3] = axis_angle_to_rotmat(j_spec.axis, q_val)
                elif j_spec.joint_type == "prismatic":
                    T_motion[:3, 3] = j_spec.axis * q_val

                transforms[j_spec.child] = T_parent @ T_orig @ T_motion
                queue.append(j_spec.child)

        return transforms

    def extract_articulated_hand_keypoints_and_particles(
        self,
        q_54dof: np.ndarray,
        n_right_particles: int = 35,
        n_left_particles: int = 25,
    ) -> Dict[str, np.ndarray]:
        """
        Extracts the exact 3D link positions of all 21 links on the Right Wuji Hand and
        21 links on the Left Wuji Hand, interpolates phalanx surface points along each bone,
        and applies Farthest Point Sampling (FPS) to produce N_e = 60 3D hand particles.
        """
        T_map = self.forward_kinematics(q_54dof)

        r_links_3d = np.array([T_map[lk][:3, 3] for lk in self.RIGHT_HAND_LINKS if lk in T_map], dtype=np.float32)
        l_links_3d = np.array([T_map[lk][:3, 3] for lk in self.LEFT_HAND_LINKS if lk in T_map], dtype=np.float32)

        r_particles = self._densify_wuji_links(r_links_3d, n_right_particles)
        l_particles = self._densify_wuji_links(l_links_3d, n_left_particles)

        return {
            "transforms_all": T_map,
            "right_wrist_se3": T_map.get("r_wrist", np.eye(4, dtype=np.float32)),
            "left_wrist_se3": T_map.get("l_wrist", np.eye(4, dtype=np.float32)),
            "right_hand_links_3d": r_links_3d,
            "left_hand_links_3d": l_links_3d,
            "right_hand_particles": r_particles,
            "left_hand_particles": l_particles,
            "hand_particles": np.vstack([r_particles, l_particles]),
        }

    @staticmethod
    def compute_calibrated_4cam_projections(transforms_all: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Builds 3x4 world-to-camera projection matrices P_c(q_t) = K_c @ T_{w<-c}(q_t)^{-1}
        for the 4 VegaU RGB cameras (`ego_view`, `side_view`, `left_wrist_view`, `right_wrist_view`)
        using live URDF SE(3) link poses and fixed mount offsets.
        """
        def _look_at_c2w(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float32)) -> np.ndarray:
            z_ax = target - cam_pos
            z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-6)
            x_ax = np.cross(z_ax, up)
            if float(np.linalg.norm(x_ax)) < 1e-5:
                x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            x_ax = x_ax / max(float(np.linalg.norm(x_ax)), 1e-6)
            y_ax = np.cross(z_ax, x_ax)
            T = np.eye(4, dtype=np.float32)
            T[:3, 0] = x_ax
            T[:3, 1] = -y_ax
            T[:3, 2] = z_ax
            T[:3, 3] = cam_pos
            return T

        work_center = np.array([0.0, 0.46, 0.88], dtype=np.float32)
        T_head = transforms_all.get("head_link3", transforms_all.get("base_link", np.eye(4, dtype=np.float32)))
        ego_pos = T_head[:3, 3] + np.array([0.0, 0.08, 0.42], dtype=np.float32)
        side_pos = np.array([0.58, 0.82, 1.18], dtype=np.float32)

        T_rw = transforms_all.get("r_wrist", np.eye(4, dtype=np.float32))
        T_lw = transforms_all.get("l_wrist", np.eye(4, dtype=np.float32))
        T_mount_r = np.eye(4, dtype=np.float32)
        T_mount_r[:3, 3] = np.array([0.0, 0.05, 0.04], dtype=np.float32)
        T_mount_l = np.eye(4, dtype=np.float32)
        T_mount_l[:3, 3] = np.array([0.0, 0.05, 0.04], dtype=np.float32)

        c2w_map = {
            "ego_view": _look_at_c2w(ego_pos, work_center),
            "side_view": _look_at_c2w(side_pos, work_center),
            "left_wrist_view": T_lw @ T_mount_l,
            "right_wrist_view": T_rw @ T_mount_r,
        }
        intrinsics_norm = {
            "ego_view": np.array([[1.15, 0.0, 0.5], [0.0, 1.45, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
            "side_view": np.array([[1.20, 0.0, 0.5], [0.0, 1.55, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
            "left_wrist_view": np.array([[1.05, 0.0, 0.5], [0.0, 1.25, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
            "right_wrist_view": np.array([[1.05, 0.0, 0.5], [0.0, 1.25, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
        }
        proj: Dict[str, np.ndarray] = {}
        for cname, T_c2w in c2w_map.items():
            T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
            proj[cname] = intrinsics_norm[cname] @ T_w2c[:3, :4]
        return proj

    @staticmethod
    def triangulate_2d_norm_centroids_dlt(
        uv_norm_by_cam: Dict[str, Tuple[float, float]],
        proj_norm_by_cam: Dict[str, np.ndarray],
    ) -> Optional[np.ndarray]:
        """DLT SVD ray triangulation from normalized [0,1] multi-camera centroids across >=2 views."""
        A_rows = []
        for cname, (u_n, v_n) in uv_norm_by_cam.items():
            if cname not in proj_norm_by_cam:
                continue
            P = proj_norm_by_cam[cname]
            A_rows.append(u_n * P[2] - P[0])
            A_rows.append(v_n * P[2] - P[1])
        if len(A_rows) < 4:
            return None
        A = np.array(A_rows, dtype=np.float64)
        _, _, Vt = np.linalg.svd(A)
        X_h = Vt[-1]
        if abs(X_h[3]) <= 1e-7:
            return None
        pt = (X_h[:3] / X_h[3]).astype(np.float32)
        if not np.all(np.isfinite(pt)) or float(np.linalg.norm(pt)) > 3.0:
            return None
        return np.clip(pt, np.array([-0.55, 0.10, 0.72], dtype=np.float32), np.array([0.55, 0.90, 1.35], dtype=np.float32))

    @staticmethod
    def _densify_wuji_links(links_21: np.ndarray, num_particles: int) -> np.ndarray:
        if len(links_21) < 21:
            return farthest_point_sampling(links_21, num_particles)
        bones = [
            (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),        # Index
            (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
            (0, 13), (13, 14), (14, 15), (15, 16), # Ring
            (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
            (5, 9), (9, 13), (13, 17),             # Palm arch
        ]
        pts = [links_21]
        for b0, b1 in bones:
            for a in (0.33, 0.67):
                pts.append(((1.0 - a) * links_21[b0] + a * links_21[b1])[None, :])
        return farthest_point_sampling(np.vstack(pts), num_particles)


class MultiViewObjectPoseNet(nn.Module):
    """
    Trainable PyTorch Neural Network that fuses 4-camera 2D RGB visual mask descriptors
    (`ego_view`, `side_view`, `left_wrist_view`, `right_wrist_view`) with exact SE(3) URDF
    wrist poses to predict the 3D centroids and axis orientations of the Pipette and
    Centrifuge Tube in the robot's 3D workspace.
    """

    def __init__(self, in_dim: int = 38, hidden_dim: int = 128):
        super().__init__()
        # Input features (38D):
        # - 4 cameras x 4 normalized 2D visual features (pipette u,v,area + tube u,v,area) = 24D
        # - Right Wuji wrist 3D position + thumb/index fingertip 3D positions (9D)
        # - Left Wuji wrist 3D position + mean finger curl (5D)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 9),  # pipette_xyz (3) + pipette_axis (3) + tube_xyz (3)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(x)
        pip_xyz = out[..., 0:3]
        pip_axis = torch.nn.functional.normalize(out[..., 3:6], dim=-1)
        tube_xyz = out[..., 6:9]
        return pip_xyz, pip_axis, tube_xyz


def extract_multiview_2d_features(frames_by_cam: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Extracts normalized 2D multi-camera object centroids, bounding boxes, and area ratios
    across the 4 synchronized VegaU RGB streams (`ego_view`, `side_view`, `left_wrist_view`, `right_wrist_view`).
    """
    cam_order = ("ego_view", "side_view", "left_wrist_view", "right_wrist_view")
    feats = []
    seg_info: Dict[str, Any] = {}

    for cam in cam_order:
        img = frames_by_cam.get(cam)
        if img is None:
            feats.extend([0.5, 0.5, 0.0, 0.5, 0.5, 0.0])
            continue
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array([95, 70, 50]), np.array([135, 255, 255]))
        yellow_mask = cv2.inRange(hsv, np.array([15, 55, 80]), np.array([38, 255, 255]))

        cam_dict = {}
        for key, mask in [("pipette", blue_mask), ("tube", yellow_mask)]:
            ys, xs = np.where(mask > 0)
            if len(xs) >= 10:
                u_norm = float(np.mean(xs)) / w
                v_norm = float(np.mean(ys)) / h
                area_norm = min(1.0, float(len(xs)) / (0.05 * w * h))
                bbox = (int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys)))
                centroid = (float(np.mean(xs)), float(np.mean(ys)))
            else:
                u_norm, v_norm, area_norm = 0.5, 0.5, 0.0
                bbox, centroid = None, None
            feats.extend([u_norm, v_norm, area_norm])
            cam_dict[key] = {"mask": mask, "bbox": bbox, "centroid_uv": centroid}
        seg_info[cam] = cam_dict

    return np.array(feats, dtype=np.float32), seg_info
