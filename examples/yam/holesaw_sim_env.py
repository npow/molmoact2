"""Pure MuJoCo physics environment for the YAM Holesaw conveyor task.

This module owns ONLY the physical simulation: the 7-DoF YAM + linear_4310 arm, moving conveyor
belt, 3D hole saws, yellow triangular distractors, open clamshell case, and three 640x480 RGB
rig cameras (`front_camera_rgb`, `left_camera_rgb`, `right_camera_rgb`).

It imports nothing from `orchestral`, `Session`, `DeclaredToolPoses`, `ChunkPlan`, policy family
tables, or evaluation harnesses, and can be hosted directly by `orchestral sim {serve,run}`:

    orchestral sim run \\
        --env examples/yam/holesaw_sim_env.py:HolesawSimEnv \\
        --env-arg belt_speed_mps=0.095 \\
        --duration 34 \\
        -- .venv/bin/python examples/yam/managed_rollout.py --deployment hs-f3a
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

_YAM_DIR = Path(__file__).resolve().parent
_I2RT_ROOT = _YAM_DIR.parents[2] / "i2rt"
if _I2RT_ROOT.is_dir() and str(_I2RT_ROOT) not in sys.path:
    sys.path.insert(0, str(_I2RT_ROOT))

YAM_JOINT_MIN = np.array([-2.61799, 0.0, 0.0, -1.69297, -1.5708, -2.0944], dtype=np.float64)
YAM_JOINT_MAX = np.array([3.14159, 3.66519, 3.14159, 1.5708, 1.5708, 2.0944], dtype=np.float64)

BELT_CENTER_X = 0.510
BELT_HALF_WIDTH = 0.115
BELT_TOP_Z = -0.052
BELT_HALF_THICK = 0.010
BELT_HALF_LEN = 2.60

CASE_CENTER_X = 0.285
CASE_CENTER_Y = 0.075
POLICY_CASE_CENTER_Y = -0.075
CASE_BOTTOM_Z = -0.052
CASE_HALF_X = 0.095
CASE_HALF_Y = 0.115
CASE_WALL_H = 0.062

FINGER_MAX_Q = 0.0475
POLICY_HOME_Q7 = np.array([-0.0673, 0.0351, 0.0105, -0.0534, -0.1495, -0.0994, 0.0036], dtype=np.float64)

DEFAULT_INSTRUCTION = "Pick up the hole saws from the moving conveyor belt and place them in the red case"

ROLE_TO_RIG_CAMERA: dict[str, str] = {
    "top": "front_camera_rgb",
    "left": "left_camera_rgb",
    "right": "right_camera_rgb",
}
ROLE_TO_SIM_CAMERA: dict[str, str] = {
    "top": "overhead_cam",
    "left": "left_wrist_cam",
    "right": "right_wrist_cam",
}


def _camera_lookat_xyaxes(
    cam_pos: np.ndarray,
    target: np.ndarray,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> str:
    fwd = target - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up = cam_up / np.linalg.norm(cam_up)
    return " ".join(f"{v:.6f}" for v in np.concatenate([right, cam_up]))


def _project_world_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    pt_world: np.ndarray,
    width: int = 640,
    height: int = 480,
) -> tuple[float, float]:
    cid = model.camera(cam_name).id
    cam_pos = data.cam_xpos[cid]
    cam_mat = data.cam_xmat[cid].reshape(3, 3)
    p_cam = cam_mat.T @ (pt_world - cam_pos)
    fovy_rad = np.deg2rad(float(model.cam_fovy[cid]))
    fy = 0.5 * height / np.tan(0.5 * fovy_rad)
    fx = fy
    z_depth = max(1e-6, -p_cam[2])
    u = 0.5 * width + fx * (p_cam[0] / z_depth)
    v = 0.5 * height - fy * (p_cam[1] / z_depth)
    return float(u), float(v)


def _compute_finger_pad_local_poses(base_xml_path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    m = mujoco.MjModel.from_xml_path(base_xml_path)
    d = mujoco.MjData(m)
    j7 = m.jnt_qposadr[m.joint("joint7").id]
    j8 = m.jnt_qposadr[m.joint("joint8").id]
    d.qpos[j7] = FINGER_MAX_Q
    d.qpos[j8] = FINGER_MAX_Q
    mujoco.mj_kinematics(m, d)

    pads: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bname, sign in (("tip_left", +1.0), ("tip_right", -1.0)):
        bid = m.body(bname).id
        p_world = np.array([0.226, sign * 0.0520, 0.1735], dtype=np.float64)
        rot_b = d.xmat[bid].reshape(3, 3)
        p_b = d.xpos[bid]
        p_local = rot_b.T @ (p_world - p_b)
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, rot_b.T.ravel())
        pads[bname] = (p_local, quat)
    return pads


def _apply_policy_rig_cameras(
    root: ET.Element,
    *,
    belt_speed_mps: float,
    holesaw_names: list[str] | None = None,
    distractor_names: list[str] | None = None,
    max_seconds: float = 34.0,
) -> None:
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "warehouse_sky",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.86 0.86 0.88",
            "rgb2": "0.74 0.74 0.76",
            "width": "128",
            "height": "128",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "matte_floor", "rgba": "0.52 0.51 0.49 1", "specular": "0.01", "shininess": "0.02"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "matte_cardboard", "rgba": "0.70 0.57 0.42 1", "specular": "0.01", "shininess": "0.02"},
    )

    for site in root.iter("site"):
        if site.get("name") == "grasp_site":
            site.set("rgba", "0 0 0 0")

    worldbody = root.find("worldbody")
    assert worldbody is not None

    for g in worldbody.findall("geom"):
        if g.get("name") == "floor":
            g.attrib.pop("rgba", None)
            g.set("material", "matte_floor")
        elif g.get("name") == "cardboard_box":
            g.attrib.pop("rgba", None)
            g.set("material", "matte_cardboard")
            g.set("size", "0.120 0.275 0.19")
            g.set("pos", f"{CASE_CENTER_X:.4f} -0.015 {CASE_BOTTOM_Z - 0.198:.4f}")

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "back_wall",
            "type": "box",
            "size": "0.05 3.5 1.8",
            "pos": "2.6 0.0 0.9",
            "rgba": "0.66 0.65 0.63 1",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    red_case = next((b for b in worldbody.findall("body") if b.get("name") == "red_case"), None)
    if red_case is not None:
        red_case.set("pos", f"{CASE_CENTER_X:.4f} {POLICY_CASE_CENTER_Y:.4f} {CASE_BOTTOM_Z:.4f}")
        lid_dy = -(2.0 * CASE_HALF_Y)
        ET.SubElement(
            red_case,
            "geom",
            {
                "name": "case_lid_floor",
                "type": "box",
                "size": f"{CASE_HALF_X:.4f} {CASE_HALF_Y:.4f} 0.008",
                "pos": f"0 {lid_dy:.4f} 0.008",
                "rgba": "0.85 0.18 0.12 1",
                "friction": "1.2 0.01 0.002",
            },
        )
        for lname, lpos, lsize in (
            ("case_lid_x_pos", f"{CASE_HALF_X - 0.006:.4f} {lid_dy:.4f} 0.022", f"0.006 {CASE_HALF_Y:.4f} 0.022"),
            ("case_lid_x_neg", f"{-(CASE_HALF_X - 0.006):.4f} {lid_dy:.4f} 0.022", f"0.006 {CASE_HALF_Y:.4f} 0.022"),
            ("case_lid_y_neg", f"0 {lid_dy - CASE_HALF_Y + 0.006:.4f} 0.022", f"{CASE_HALF_X:.4f} 0.006 0.022"),
        ):
            ET.SubElement(
                red_case,
                "geom",
                {"name": lname, "type": "box", "size": lsize, "pos": lpos, "rgba": "0.85 0.18 0.12 1"},
            )

    y_step = max(0.45, 4.8 * belt_speed_mps)
    y_first = max(0.28, 4.2 * belt_speed_mps)
    saw_positions = [
        ("holesaw_1_med", 0.505, y_first + 0.0 * y_step),
        ("holesaw_2_narrow", 0.490, y_first + 1.0 * y_step),
        ("holesaw_3_wide", 0.525, y_first + 2.0 * y_step),
        ("holesaw_4_lying", 0.500, y_first + 3.0 * y_step),
    ]
    dist_positions = [
        ("yellow_tri_1", 0.520, y_first + 0.5 * y_step),
        ("yellow_tri_2", 0.485, y_first + 1.5 * y_step),
        ("yellow_tri_3", 0.515, y_first + 2.5 * y_step),
        ("yellow_tri_4", 0.495, y_first + 3.5 * y_step),
    ]
    pos_map = {name: (x, y) for name, x, y in saw_positions + dist_positions}
    for b in worldbody.findall("body"):
        bname = b.get("name", "")
        if bname in pos_map:
            old_z = float(b.get("pos", "0 0 0").split()[2])
            nx, ny = pos_map[bname]
            b.set("pos", f"{nx:.4f} {ny:.4f} {old_z:.4f}")

    extra_saws = []
    extra_dists = []
    if max_seconds >= 20.0:
        extra_saws.extend([
            ("holesaw_5_med", 0.505, y_first + 4.0 * y_step, 0.021, 0.026),
            ("holesaw_6_wide", 0.520, y_first + 5.0 * y_step, 0.025, 0.025),
        ])
        extra_dists.extend([
            ("yellow_tri_5", 0.515, y_first + 4.5 * y_step),
            ("yellow_tri_6", 0.490, y_first + 5.5 * y_step),
        ])
    if max_seconds >= 42.0:
        extra_saws.extend([
            ("holesaw_7_med", 0.500, y_first + 6.0 * y_step, 0.021, 0.026),
            ("holesaw_8_narrow", 0.492, y_first + 7.0 * y_step, 0.016, 0.026),
        ])
        extra_dists.extend([
            ("yellow_tri_7", 0.518, y_first + 6.5 * y_step),
            ("yellow_tri_8", 0.488, y_first + 7.5 * y_step),
        ])

    for sname, sx, sy, rad, hh in extra_saws:
        sz = BELT_TOP_Z + hh + 0.001
        b = ET.SubElement(worldbody, "body", {"name": sname, "pos": f"{sx:.4f} {sy:.4f} {sz:.4f}", "quat": "1 0 0 0"})
        ET.SubElement(b, "freejoint", {"name": f"{sname}_free"})
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{sname}_cyl",
                "type": "cylinder",
                "size": f"{rad:.4f} {hh:.4f}",
                "mass": "0.085",
                "rgba": "0.96 0.96 0.97 1",
                "friction": "1.8 0.01 0.002",
                "condim": "4",
                "solref": "0.014 1",
                "solimp": "0.90 0.96 0.002",
            },
        )
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{sname}_bore",
                "type": "cylinder",
                "size": f"{rad * 0.65:.4f} 0.001",
                "pos": f"0 0 {hh + 0.0004:.4f}",
                "rgba": "0.18 0.19 0.20 1",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0.0001",
            },
        )
        if holesaw_names is not None:
            holesaw_names.append(sname)

    for dname, dx, dy in extra_dists:
        b = ET.SubElement(worldbody, "body", {"name": dname, "pos": f"{dx:.4f} {dy:.4f} {BELT_TOP_Z + 0.016:.4f}"})
        ET.SubElement(b, "freejoint", {"name": f"{dname}_free"})
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{dname}_base",
                "type": "box",
                "size": "0.022 0.022 0.014",
                "mass": "0.045",
                "rgba": "0.96 0.80 0.05 1",
                "friction": "1.2 0.008 0.002",
            },
        )
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{dname}_fin",
                "type": "box",
                "size": "0.014 0.026 0.015",
                "euler": "0 0 0.52",
                "rgba": "0.96 0.80 0.05 1",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0.0001",
            },
        )
        if distractor_names is not None:
            distractor_names.append(dname)

    gripper_body = next(b for b in root.iter("body") if b.get("name") == "gripper")
    lw_pos = np.array([-0.058, 0.0, -0.032], dtype=np.float64)
    lw_tgt = np.array([-0.012, 0.0, -0.235], dtype=np.float64)
    ET.SubElement(
        gripper_body,
        "camera",
        {
            "name": "left_wrist_cam",
            "pos": " ".join(f"{v:.4f}" for v in lw_pos),
            "xyaxes": _camera_lookat_xyaxes(lw_pos, lw_tgt, up=np.array([-1.0, 0.0, 0.0])),
            "fovy": "58",
        },
    )

    ov_cam = next((c for c in worldbody.findall("camera") if c.get("name") == "overhead_cam"), None)
    if ov_cam is not None:
        worldbody.remove(ov_cam)
    ov_pos = np.array([0.12, 0.22, 0.62], dtype=np.float64)
    ov_tgt = np.array([0.43, 0.19, -0.05], dtype=np.float64)
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "overhead_cam",
            "pos": " ".join(f"{v:.4f}" for v in ov_pos),
            "xyaxes": _camera_lookat_xyaxes(ov_pos, ov_tgt, up=np.array([1.0, -0.15, 0.0])),
            "fovy": "46",
        },
    )

    right_park = ET.SubElement(worldbody, "body", {"name": "parked_right_gripper", "pos": "0.14 0.48 0.168"})
    ET.SubElement(
        right_park,
        "geom",
        {
            "name": "rp_housing",
            "type": "box",
            "size": "0.05 0.028 0.022",
            "pos": "-0.03 0 0",
            "rgba": "0.14 0.14 0.16 1",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    for side, sy in (("l", 0.007), ("r", -0.007)):
        ET.SubElement(
            right_park,
            "geom",
            {
                "name": f"rp_finger_{side}",
                "type": "box",
                "size": "0.048 0.005 0.012",
                "pos": f"0.075 {sy:.4f} -0.01",
                "rgba": "0.18 0.19 0.21 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
    rw_pos = np.array([0.025, 0.0, 0.058], dtype=np.float64)
    rw_tgt = np.array([0.235, 0.0, 0.012], dtype=np.float64)
    ET.SubElement(
        right_park,
        "camera",
        {
            "name": "right_wrist_cam",
            "pos": " ".join(f"{v:.4f}" for v in rw_pos),
            "xyaxes": _camera_lookat_xyaxes(rw_pos, rw_tgt, up=np.array([0.0, 0.0, 1.0])),
            "fovy": "58",
        },
    )


def build_holesaw_sim_model(
    *,
    belt_speed_mps: float = 0.095,
    include_wrist_mount: bool = False,
    policy_rig_cameras: bool = True,
    max_seconds: float = 34.0,
) -> tuple[mujoco.MjModel, list[str], list[str]]:
    """Build the MuJoCo holesaw conveyor scene using the i2rt YAM + linear_4310 model."""
    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

    base_xml = combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310)
    pads = _compute_finger_pad_local_poses(base_xml)

    tree = ET.parse(base_xml)
    root = tree.getroot()

    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("impratio", "10")
    opt.set("noslip_iterations", "0")

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    gl = vis.find("global")
    if gl is None:
        gl = ET.SubElement(vis, "global")
    gl.set("offwidth", "640")
    gl.set("offheight", "480")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.set("ambient", "0.42 0.42 0.42")
    hl.set("diffuse", "0.65 0.65 0.65")
    hl.set("specular", "0.15 0.15 0.15")

    arm_link_colors = {
        "base": "0.14 0.14 0.16 1",
        "link1": "0.16 0.16 0.18 1",
        "link2": "0.14 0.15 0.17 1",
        "link3": "0.16 0.16 0.18 1",
        "link4": "0.14 0.14 0.16 1",
        "link5": "0.16 0.16 0.18 1",
        "gripper": "0.12 0.12 0.14 1",
        "tip_left": "0.18 0.19 0.21 1",
        "tip_right": "0.18 0.19 0.21 1",
    }
    for body in root.iter("body"):
        bname = body.get("name", "")
        if bname in arm_link_colors or bname == "link6":
            body.set("gravcomp", "1")
        for g in body.findall("geom"):
            if bname in arm_link_colors:
                g.set("rgba", arm_link_colors[bname])
            if bname in ("base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right"):
                g.set("contype", "0")
                g.set("conaffinity", "0")

        if bname in pads:
            p_loc, q_loc = pads[bname]
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"{bname}_pad",
                    "type": "box",
                    "size": "0.030 0.005 0.020",
                    "pos": " ".join(f"{v:.6f}" for v in p_loc),
                    "quat": " ".join(f"{v:.6f}" for v in q_loc),
                    "rgba": "0.15 0.15 0.16 1",
                    "friction": "2.6 0.015 0.003",
                    "condim": "4",
                    "solref": "0.014 1",
                    "solimp": "0.90 0.96 0.002",
                },
            )
        if include_wrist_mount and bname == "gripper":
            ET.SubElement(
                body,
                "geom",
                {
                    "name": "wrist_cam_mount",
                    "type": "box",
                    "size": "0.022 0.018 0.016",
                    "pos": "0.0 0.048 -0.020",
                    "rgba": "0.92 0.92 0.92 1",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )

    worldbody = root.find("worldbody")
    assert worldbody is not None

    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": "0.45 0.15 1.6",
            "dir": "0 0 -1",
            "diffuse": "0.95 0.95 0.95",
            "specular": "0.25 0.25 0.25",
            "castshadow": "false",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": "0.0 0.6 1.2",
            "dir": "0.4 -0.4 -0.8",
            "diffuse": "0.45 0.45 0.45",
            "specular": "0.1 0.1 0.1",
            "castshadow": "false",
        },
    )

    ov_pos = np.array([0.08, 0.12, 0.66], dtype=np.float64)
    ov_tgt = np.array([0.50, 0.21, BELT_TOP_Z], dtype=np.float64)
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "overhead_cam",
            "pos": " ".join(f"{v:.4f}" for v in ov_pos),
            "xyaxes": _camera_lookat_xyaxes(ov_pos, ov_tgt, up=np.array([0.0, 0.0, 1.0])),
            "fovy": "48",
        },
    )
    sc_pos = np.array([-0.22, -0.58, 0.50], dtype=np.float64)
    sc_tgt = np.array([0.40, 0.08, 0.02], dtype=np.float64)
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "side_cam",
            "pos": " ".join(f"{v:.4f}" for v in sc_pos),
            "xyaxes": _camera_lookat_xyaxes(sc_pos, sc_tgt),
            "fovy": "46",
        },
    )

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": "3 3 0.1",
            "pos": "0 0 -0.45",
            "rgba": "0.48 0.46 0.42 1",
        },
    )

    belt_half_len = max(BELT_HALF_LEN, 16.0 * belt_speed_mps, 0.65 * max_seconds * belt_speed_mps + 1.2)
    belt_body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "conveyor_belt",
            "pos": f"{BELT_CENTER_X:.4f} {belt_half_len - 0.80:.4f} {BELT_TOP_Z - BELT_HALF_THICK:.4f}",
        },
    )
    ET.SubElement(
        belt_body,
        "joint",
        {"name": "belt_slide", "type": "slide", "axis": "0 -1 0", "limited": "false", "damping": "0.0"},
    )
    ET.SubElement(belt_body, "inertial", {"pos": "0 0 0", "mass": "50.0", "diaginertia": "10 10 10"})
    ET.SubElement(
        belt_body,
        "geom",
        {
            "name": "belt_surface",
            "type": "box",
            "size": f"{BELT_HALF_WIDTH:.4f} {belt_half_len:.4f} {BELT_HALF_THICK:.4f}",
            "rgba": "0.055 0.058 0.062 1",
            "friction": "1.4 0.008 0.002",
            "condim": "4",
            "solref": "0.008 1",
        },
    )

    for side, sx in (("near", BELT_CENTER_X - BELT_HALF_WIDTH - 0.015), ("far", BELT_CENTER_X + BELT_HALF_WIDTH + 0.015)):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"rail_{side}",
                "type": "box",
                "size": "0.014 1.6 0.016",
                "pos": f"{sx:.4f} 0.45 {BELT_TOP_Z - 0.012:.4f}",
                "rgba": "0.70 0.72 0.75 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "cardboard_box",
            "type": "box",
            "size": "0.10 0.12 0.19",
            "pos": f"{CASE_CENTER_X:.4f} {CASE_CENTER_Y:.4f} {CASE_BOTTOM_Z - 0.205:.4f}",
            "rgba": "0.62 0.49 0.34 1",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    case_body = ET.SubElement(
        worldbody,
        "body",
        {"name": "red_case", "pos": f"{CASE_CENTER_X:.4f} {CASE_CENTER_Y:.4f} {CASE_BOTTOM_Z:.4f}"},
    )
    ET.SubElement(
        case_body,
        "geom",
        {
            "name": "case_floor",
            "type": "box",
            "size": f"{CASE_HALF_X:.4f} {CASE_HALF_Y:.4f} 0.008",
            "pos": "0 0 -0.008",
            "rgba": "0.07 0.07 0.08 1",
            "friction": "1.2 0.01 0.002",
        },
    )
    wall_t = 0.008
    for wname, wpos, wsize in (
        ("case_wall_px", f"{CASE_HALF_X:.4f} 0 {CASE_WALL_H/2:.4f}", f"{wall_t} {CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}"),
        ("case_wall_nx", f"{-CASE_HALF_X:.4f} 0 {CASE_WALL_H/2:.4f}", f"{wall_t} {CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}"),
        ("case_wall_py", f"0 {CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}", f"{CASE_HALF_X:.4f} {wall_t} {CASE_WALL_H/2:.4f}"),
        ("case_wall_ny", f"0 {-CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}", f"{CASE_HALF_X:.4f} {wall_t} {CASE_WALL_H/2:.4f}"),
    ):
        ET.SubElement(case_body, "geom", {"name": wname, "type": "box", "pos": wpos, "size": wsize, "rgba": "0.84 0.18 0.08 1"})

    dt_spacing = 4.6
    y_step = max(0.55, dt_spacing * belt_speed_mps)
    y_first = max(0.62, 1.4 * belt_speed_mps + 0.45)
    holesaw_names: list[str] = []
    for sname, sx, sy, rad, hh, lying in (
        ("holesaw_1_med", 0.515, y_first + 0.0 * y_step, 0.021, 0.026, False),
        ("holesaw_2_narrow", 0.485, y_first + 1.0 * y_step, 0.015, 0.026, False),
        ("holesaw_3_wide", 0.540, y_first + 2.0 * y_step, 0.026, 0.025, False),
        ("holesaw_4_lying", 0.505, y_first + 3.0 * y_step, 0.018, 0.026, True),
    ):
        holesaw_names.append(sname)
        sz = BELT_TOP_Z + (rad + 0.001 if lying else hh + 0.001)
        quat = "0.707107 0.707107 0 0" if lying else "1 0 0 0"
        b = ET.SubElement(worldbody, "body", {"name": sname, "pos": f"{sx:.4f} {sy:.4f} {sz:.4f}", "quat": quat})
        ET.SubElement(b, "freejoint", {"name": f"{sname}_free"})
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{sname}_cyl",
                "type": "cylinder",
                "size": f"{rad:.4f} {hh:.4f}",
                "mass": "0.085",
                "rgba": "0.96 0.96 0.97 1",
                "friction": "1.8 0.01 0.002",
                "condim": "4",
                "solref": "0.014 1",
                "solimp": "0.90 0.96 0.002",
            },
        )
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{sname}_bore",
                "type": "cylinder",
                "size": f"{rad * 0.65:.4f} 0.001",
                "pos": f"0 0 {hh + 0.0004:.4f}",
                "rgba": "0.18 0.19 0.20 1",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0.0001",
            },
        )

    distractor_names: list[str] = []
    for dname, dx, dy in (
        ("yellow_tri_1", 0.505, max(0.35, y_first - 0.5 * y_step)),
        ("yellow_tri_2", 0.530, y_first + 0.5 * y_step),
        ("yellow_tri_3", 0.490, y_first + 1.5 * y_step),
        ("yellow_tri_4", 0.520, y_first + 2.5 * y_step),
    ):
        distractor_names.append(dname)
        b = ET.SubElement(worldbody, "body", {"name": dname, "pos": f"{dx:.4f} {dy:.4f} {BELT_TOP_Z + 0.016:.4f}"})
        ET.SubElement(b, "freejoint", {"name": f"{dname}_free"})
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{dname}_base",
                "type": "box",
                "size": "0.022 0.022 0.014",
                "mass": "0.045",
                "rgba": "0.96 0.80 0.05 1",
                "friction": "1.2 0.008 0.002",
            },
        )
        ET.SubElement(
            b,
            "geom",
            {
                "name": f"{dname}_fin",
                "type": "box",
                "size": "0.014 0.026 0.015",
                "euler": "0 0 0.52",
                "rgba": "0.96 0.80 0.05 1",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0.0001",
            },
        )

    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    for jname, kp, kv, flim in (
        ("joint1", 150, 4.5, 28),
        ("joint2", 150, 4.5, 28),
        ("joint3", 130, 4.0, 28),
        ("joint4", 80, 2.0, 10),
        ("joint5", 60, 1.5, 10),
        ("joint6", 50, 1.2, 10),
    ):
        ET.SubElement(
            act,
            "position",
            {"name": f"act_{jname}", "joint": jname, "kp": str(kp), "kv": str(kv), "forcerange": f"-{flim} {flim}"},
        )
    for jname in ("joint7", "joint8"):
        ET.SubElement(
            act,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": "450",
                "kv": "28",
                "ctrlrange": f"0 {FINGER_MAX_Q}",
                "forcerange": "-14 14",
            },
        )
    ET.SubElement(act, "velocity", {"name": "act_belt_vel", "joint": "belt_slide", "kv": "800", "forcerange": "-500 500"})

    if policy_rig_cameras:
        _apply_policy_rig_cameras(
            root,
            belt_speed_mps=belt_speed_mps,
            holesaw_names=holesaw_names,
            distractor_names=distractor_names,
            max_seconds=max_seconds,
        )
    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)
    return model, holesaw_names, distractor_names


def is_inside_red_case(
    pos: np.ndarray,
    *,
    case_center_y: float = POLICY_CASE_CENTER_Y,
    clamshell: bool = True,
) -> bool:
    y_min = (case_center_y - 3.0 * CASE_HALF_Y + 0.005) if clamshell else (case_center_y - CASE_HALF_Y + 0.005)
    y_max = case_center_y + CASE_HALF_Y - 0.005
    return (
        abs(float(pos[0]) - CASE_CENTER_X) <= CASE_HALF_X - 0.005
        and y_min <= float(pos[1]) <= y_max
        and CASE_BOTTOM_Z - 0.015 <= float(pos[2]) <= CASE_BOTTOM_Z + 0.12
    )


class HolesawSimEnv:
    """Real-time-capable MuJoCo environment for the YAM Holesaw conveyor rig."""

    def __init__(
        self,
        *,
        belt_speed_mps: float = 0.095,
        target_count: int = 3,
        control_hz: float = 30.0,
        max_seconds: float = 34.0,
        cameras: Sequence[str] = ("top", "left", "right"),
        crop_400: bool = False,
        policy_rig_cameras: bool = True,
        instruction: str = DEFAULT_INSTRUCTION,
        settle_s: float = 1.5,
        out_video: str | Path | None = None,
        video_fps: int = 15,
    ) -> None:
        if control_hz <= 0:
            raise ValueError("control_hz must be positive")
        if target_count <= 0:
            raise ValueError("target_count must be positive")
        unknown_roles = [r for r in cameras if r not in ROLE_TO_SIM_CAMERA]
        if unknown_roles:
            raise ValueError(f"unknown camera roles {unknown_roles}; expected subset of {sorted(ROLE_TO_SIM_CAMERA)}")

        self.belt_speed_mps = float(belt_speed_mps)
        self.target_count = int(target_count)
        self.control_hz = float(control_hz)
        self.action_dim = 7
        self.max_seconds = float(max_seconds)
        self.max_steps = max(1, int(round(self.max_seconds * self.control_hz)))
        self.camera_roles = tuple(cameras) if policy_rig_cameras else ("top",)
        self.crop_400 = bool(crop_400)
        self.policy_rig_cameras = bool(policy_rig_cameras)
        self._case_center_y = POLICY_CASE_CENTER_Y if self.policy_rig_cameras else CASE_CENTER_Y
        self.instruction = str(instruction)
        self.settle_s = float(settle_s)
        self.out_video = Path(out_video).expanduser() if out_video is not None else None
        self.video_fps = int(video_fps)

        self.model, self.holesaw_names, self.distractor_names = build_holesaw_sim_model(
            belt_speed_mps=self.belt_speed_mps,
            include_wrist_mount=not self.policy_rig_cameras,
            policy_rig_cameras=self.policy_rig_cameras,
            max_seconds=self.max_seconds,
        )
        self.data = mujoco.MjData(self.model)

        self._arm_qids = [self.model.jnt_qposadr[self.model.joint(f"joint{i}").id] for i in range(1, 7)]
        self._j7_qid = self.model.jnt_qposadr[self.model.joint("joint7").id]
        self._j8_qid = self.model.jnt_qposadr[self.model.joint("joint8").id]
        self._belt_dof = self.model.jnt_dofadr[self.model.joint("belt_slide").id]
        self._holesaw_bids = [self.model.body(name).id for name in self.holesaw_names]
        self._distractor_bids = [self.model.body(name).id for name in self.distractor_names]
        self._grasp_site_id = self.model.site("grasp_site").id

        phys_dt = float(self.model.opt.timestep)
        self._ctrl_steps = max(1, int(round((1.0 / self.control_hz) / phys_dt)))
        self._vid_stride = max(1, int(round(self.control_hz / max(1, self.video_fps))))

        self._tls = threading.local()
        self._renderers: list[mujoco.Renderer] = []
        self._renderers_lock = threading.Lock()

        self._prev_q6_safe: np.ndarray | None = None
        self._done_since_t: float | None = None
        self._tick_idx = 0
        self._max_reach_x = -10.0
        self._min_belt_z = 10.0
        self._saw_min_dist = 10.0
        self._distractor_min_dist = 10.0
        self._frames_out: list[np.ndarray] = []
        self._video_written = False
        self.q_history: list[np.ndarray] = []
        self.success_diagnostics: dict[str, Any] = {}

    def _renderer(self) -> mujoco.Renderer:
        renderer = getattr(self._tls, "renderer", None)
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._tls.renderer = renderer
            with self._renderers_lock:
                self._renderers.append(renderer)
        return renderer

    def _close_thread_renderers(self) -> None:
        with self._renderers_lock:
            renderers = list(self._renderers)
            self._renderers.clear()
        self._tls = threading.local()
        for renderer in renderers:
            renderer.close()

    def measured_q7(self) -> np.ndarray:
        finger_norm = float(
            np.clip(0.5 * (self.data.qpos[self._j7_qid] + self.data.qpos[self._j8_qid]) / FINGER_MAX_Q, 0.0, 1.0)
        )
        return np.array(
            [self.data.qpos[qid] for qid in self._arm_qids] + [finger_norm],
            dtype=np.float32,
        )

    def _snapshot_observation(self) -> dict[str, Any]:
        renderer = self._renderer()
        q_cur = self.measured_q7()
        cams: dict[str, np.ndarray] = {}
        for role in self.camera_roles:
            renderer.update_scene(self.data, camera=ROLE_TO_SIM_CAMERA[role])
            raw = renderer.render().copy()
            cams[ROLE_TO_RIG_CAMERA[role]] = np.ascontiguousarray(raw[40:440, :]) if self.crop_400 else raw
        return {
            "state": q_cur,
            "cameras": cams,
            "prompt": self.instruction,
        }

    def _update_diagnostics(self) -> tuple[list[str], list[str]]:
        holesaws_in_case = [
            name
            for name, bid in zip(self.holesaw_names, self._holesaw_bids)
            if is_inside_red_case(
                self.data.xpos[bid],
                case_center_y=self._case_center_y,
                clamshell=self.policy_rig_cameras,
            )
        ]
        distractors_in_case = [
            name
            for name, bid in zip(self.distractor_names, self._distractor_bids)
            if is_inside_red_case(
                self.data.xpos[bid],
                case_center_y=self._case_center_y,
                clamshell=self.policy_rig_cameras,
            )
        ]
        holesaw_positions = {
            name: np.round(self.data.xpos[bid], 3).tolist()
            for name, bid in zip(self.holesaw_names, self._holesaw_bids)
        }
        self.success_diagnostics = {
            "belt_speed_mps": self.belt_speed_mps,
            "sim_time_s": round(float(self.data.time), 2),
            "physical_holesaws_in_case": holesaws_in_case,
            "physical_holesaws_count": len(holesaws_in_case),
            "physical_distractors_in_case": distractors_in_case,
            "distractor_min_clearance_m": round(self._distractor_min_dist, 3),
            "saw_min_dist_m": round(self._saw_min_dist, 3),
            "max_reach_x_m": round(self._max_reach_x, 3),
            "min_belt_z_m": round(self._min_belt_z, 3) if self._min_belt_z < 9.0 else None,
            "holesaw_final_positions": holesaw_positions,
            "out_video": str(self.out_video) if self.out_video is not None else None,
        }
        return holesaws_in_case, distractors_in_case

    def reset(self, *, seed: int = 0) -> dict[str, Any]:
        self._close_thread_renderers()
        mujoco.mj_resetData(self.model, self.data)

        for k, qid in enumerate(self._arm_qids):
            self.data.qpos[qid] = float(POLICY_HOME_Q7[k])
            self.data.ctrl[k] = float(POLICY_HOME_Q7[k])
        self.data.qpos[self._j7_qid] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
        self.data.qpos[self._j8_qid] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
        self.data.ctrl[6] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
        self.data.ctrl[7] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
        self.data.ctrl[8] = float(self.belt_speed_mps)

        if int(seed) != 0:
            rng = np.random.default_rng(int(seed))
            for bname in self.holesaw_names + self.distractor_names:
                qadr = self.model.jnt_qposadr[self.model.joint(f"{bname}_free").id]
                self.data.qpos[qadr + 0] += float(rng.uniform(-0.010, 0.010))
                self.data.qpos[qadr + 1] += float(rng.uniform(-0.015, 0.015))

        self.data.qvel[self._belt_dof] = float(self.belt_speed_mps)
        for bname in self.holesaw_names + self.distractor_names:
            fj_id = self.model.joint(f"{bname}_free").id
            dof_adr = self.model.jnt_dofadr[fj_id]
            self.data.qvel[dof_adr + 1] = -float(self.belt_speed_mps)

        mujoco.mj_forward(self.model, self.data)

        self._prev_q6_safe = None
        self._done_since_t = None
        self._tick_idx = 0
        self._max_reach_x = -10.0
        self._min_belt_z = 10.0
        self._saw_min_dist = 10.0
        self._distractor_min_dist = 10.0
        self._frames_out.clear()
        self._video_written = False
        self.q_history.clear()
        self._update_diagnostics()

        obs = self._snapshot_observation()
        self._close_thread_renderers()
        return obs

    def realtime_hold_action(self, last_applied: Any, action_dim: int = 7) -> np.ndarray:
        if last_applied is not None:
            return np.asarray(last_applied, dtype=np.float32).reshape(action_dim)
        return POLICY_HOME_Q7.astype(np.float32)[:action_dim]

    def step_chunk(
        self,
        actions: np.ndarray,
        count: int,
    ) -> tuple[dict[str, Any], bool, bool, dict[str, Any]]:
        arr = np.asarray(actions, dtype=np.float32).reshape(-1, self.action_dim)
        settled = False
        success = False
        substeps = max(1, round(60.0 / self.control_hz))
        steps_per_sub = max(1, self._ctrl_steps // substeps)

        for row_idx in range(min(int(count), len(arr))):
            row7 = arr[row_idx]
            q_cur = self.measured_q7()
            self.q_history.append(q_cur.copy())

            delta = np.clip(row7[:6] - q_cur[:6], -0.5, 0.5)
            q6_safe = np.clip(q_cur[:6] + delta, YAM_JOINT_MIN, YAM_JOINT_MAX)
            g_safe = float(np.clip(row7[6], 0.0, 1.0))
            self.data.ctrl[6] = FINGER_MAX_Q * g_safe
            self.data.ctrl[7] = FINGER_MAX_Q * g_safe
            self.data.ctrl[8] = float(self.belt_speed_mps)

            rem_steps = self._ctrl_steps
            for sub_i in range(1, substeps + 1):
                alpha = sub_i / substeps
                q6_sub = (
                    q6_safe
                    if self._prev_q6_safe is None
                    else ((1.0 - alpha) * self._prev_q6_safe + alpha * q6_safe)
                )
                for k in range(6):
                    self.data.ctrl[k] = float(q6_sub[k])
                n_s = rem_steps if sub_i == substeps else min(steps_per_sub, rem_steps)
                for _ in range(n_s):
                    mujoco.mj_step(self.model, self.data)
                rem_steps -= n_s
            self._prev_q6_safe = q6_safe.copy()

            p_grasp = self.data.site_xpos[self._grasp_site_id]
            self._max_reach_x = max(self._max_reach_x, float(p_grasp[0]))
            if p_grasp[0] > 0.36:
                self._min_belt_z = min(self._min_belt_z, float(p_grasp[2]))
            for bid in self._holesaw_bids:
                self._saw_min_dist = min(self._saw_min_dist, float(np.linalg.norm(p_grasp - self.data.xpos[bid])))
            for bid in self._distractor_bids:
                self._distractor_min_dist = min(
                    self._distractor_min_dist, float(np.linalg.norm(p_grasp - self.data.xpos[bid]))
                )

            holesaws_in_case, distractors_in_case = self._update_diagnostics()
            in_case_now = len(holesaws_in_case)

            if self.out_video is not None and self._tick_idx % self._vid_stride == 0:
                renderer = self._renderer()
                panes = [
                    ("overhead_cam", f"overhead t={float(self.data.time):.1f}s"),
                    ("side_cam", f"sim in_case={in_case_now}/{self.target_count}"),
                ]
                if self.policy_rig_cameras:
                    panes.insert(1, ("left_wrist_cam", f"left_wrist grip={g_safe:.2f} q0={q_cur[0]:+.2f}"))
                rendered_panes = []
                for cname, title in panes:
                    renderer.update_scene(self.data, camera=cname)
                    im = renderer.render().copy()
                    cv2.putText(
                        im, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 180), 2, cv2.LINE_AA
                    )
                    rendered_panes.append(im)
                self._frames_out.append(np.hstack(rendered_panes))

            self._tick_idx += 1
            if in_case_now >= self.target_count and g_safe > 0.6:
                if self._done_since_t is None:
                    self._done_since_t = float(self.data.time)
                elif float(self.data.time) - self._done_since_t >= self.settle_s:
                    settled = True
                    success = len(distractors_in_case) == 0
                    break
            else:
                self._done_since_t = None

        obs = self._snapshot_observation()
        return obs, settled, success, dict(self.success_diagnostics)

    def _flush_video(self) -> None:
        if self._video_written or self.out_video is None or not self._frames_out:
            return
        self._video_written = True
        self.out_video.parent.mkdir(parents=True, exist_ok=True)
        h, w = self._frames_out[0].shape[:2]
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(self.video_fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
            str(self.out_video),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for frame in self._frames_out:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait()

    def close(self) -> None:
        try:
            self._flush_video()
        finally:
            self._close_thread_renderers()


__all__ = [
    "DEFAULT_INSTRUCTION",
    "FINGER_MAX_Q",
    "HolesawSimEnv",
    "POLICY_CASE_CENTER_Y",
    "POLICY_HOME_Q7",
    "ROLE_TO_RIG_CAMERA",
    "ROLE_TO_SIM_CAMERA",
    "build_holesaw_sim_model",
    "is_inside_red_case",
]
