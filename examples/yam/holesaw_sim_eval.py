"""Closed-loop MuJoCo physics simulator proving ``HolesawConveyorController`` end-to-end.

Uses the exact ``i2rt`` YAM + ``linear_4310`` MuJoCo robot model, a real moving conveyor
belt with native MuJoCo Coulomb contact friction, free-joint 3D white hole saws (narrow,
medium, wide, and lying-down) interspersed with yellow triangular distractors, an open
red foam-lined case, and a rendered 640x480 overhead RGB camera.

Zero ground-truth object state is passed to the controller: ``HolesawConveyorController``
receives ONLY the rendered overhead RGB frames and simulated 7-DoF joint encoders.

Example:
    PYTHONPATH=examples/yam:../i2rt .venv/bin/python examples/yam/holesaw_sim_eval.py \\
        --belt-speed 0.095 --target-count 3 --out-video /tmp/holesaw_sim.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_I2RT_ROOT = Path(__file__).resolve().parents[3] / "i2rt"
if _I2RT_ROOT.is_dir() and str(_I2RT_ROOT) not in sys.path:
    sys.path.insert(0, str(_I2RT_ROOT))

from holesaw_conveyor_controller import (  # noqa: E402
    HolesawBeltCalib,
    HolesawConveyorController,
    YAM_JOINT_MAX,
    YAM_JOINT_MIN,
    draw_debug_overlay,
)

# Scene physical constants matching the real YAM holesaw rig geometry.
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


def _camera_lookat_xyaxes(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> str:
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
) -> Tuple[float, float]:
    """Project a 3D world point onto a MuJoCo pinhole camera (u, v)."""
    cid = model.camera(cam_name).id
    cam_pos = data.cam_xpos[cid]
    cam_mat = data.cam_xmat[cid].reshape(3, 3)  # cols: right (+x), up (+y), back (+z)
    p_cam = cam_mat.T @ (pt_world - cam_pos)
    # MuJoCo camera looks along -Z.
    fovy_rad = np.deg2rad(float(model.cam_fovy[cid]))
    fy = 0.5 * height / np.tan(0.5 * fovy_rad)
    fx = fy
    z_depth = max(1e-6, -p_cam[2])
    u = 0.5 * width + fx * (p_cam[0] / z_depth)
    v = 0.5 * height - fy * (p_cam[1] / z_depth)
    return float(u), float(v)


def _compute_finger_pad_local_poses(base_xml_path: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Compute crisp box finger-pad local pose inside tip_left and tip_right bodies."""
    m = mujoco.MjModel.from_xml_path(base_xml_path)
    d = mujoco.MjData(m)
    j7 = m.jnt_qposadr[m.joint("joint7").id]
    j8 = m.jnt_qposadr[m.joint("joint8").id]
    d.qpos[j7] = FINGER_MAX_Q
    d.qpos[j8] = FINGER_MAX_Q
    mujoco.mj_kinematics(m, d)

    pads: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for bname, sign in (("tip_left", +1.0), ("tip_right", -1.0)):
        bid = m.body(bname).id
        # At q=0.0475, inner pad surface sits at y = sign * 0.0470, x in [0.195, 0.254], z in [0.155, 0.192].
        # Put a 10mm-thick pad centered at y = sign * 0.0520 so its inner face is at y = sign * 0.0470
        # (which closes cleanly to y = 0.000 at q=0!).
        p_world = np.array([0.226, sign * 0.0520, 0.1735], dtype=np.float64)
        R_b = d.xmat[bid].reshape(3, 3)
        p_b = d.xpos[bid]
        p_local = R_b.T @ (p_world - p_b)
        # Express world-axis-aligned box orientation in body local frame.
        R_local = R_b.T
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, R_local.ravel())
        pads[bname] = (p_local, quat)
    return pads


def build_holesaw_sim_model(
    *,
    belt_speed_mps: float = 0.095,
    include_wrist_mount: bool = True,
    policy_rig_cameras: bool = False,
    max_seconds: float = 34.0,
) -> Tuple[mujoco.MjModel, List[str], List[str]]:
    """Build the complete MuJoCo holesaw conveyor scene using the real i2rt YAM model."""
    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

    base_xml = combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310)
    pads = _compute_finger_pad_local_poses(base_xml)

    tree = ET.parse(base_xml)
    root = tree.getroot()

    # Physics options: crisp contacts, 2ms timestep, implicitfast integrator.
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("impratio", "10")
    opt.set("noslip_iterations", "0")

    # Visual framebuffer & bright warehouse ambient lighting matching the real rig.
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

    # Gravity compensation on all YAM links (matching hardware gravcomp=1) + realistic dark finish.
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
            # Disable raw concave STL collisions on arm & L-brackets; use crisp finger pad boxes below.
            if bname in ("base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right"):
                g.set("contype", "0")
                g.set("conaffinity", "0")

        # Add high-friction box finger pads aligned with STL tips.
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

        # Optional white camera housing on link6 (just like the real rig's wrist mount!)
        # to prove our CV tracker ignores the arm's own white hardware.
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

    # Overhead studio lighting matching the bright warehouse rig.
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

    # Cameras:
    # 1) overhead_cam: angled D435-like view where belt runs diagonally left-to-right & red case is lower-right.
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
    # 2) side_cam: crisp 3/4 view showing robot arm, moving belt, hole saws, yellow triangles, and red case.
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

    # Concrete floor.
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

    # Moving matte black conveyor belt body (native MuJoCo slide joint along -Y!).
    # Scale belt slab length with speed so even 10x (~1.0 m/s) runs never run out of belt.
    belt_half_len = max(BELT_HALF_LEN, 16.0 * belt_speed_mps)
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
        {
            "name": "belt_slide",
            "type": "slide",
            "axis": "0 -1 0",
            "limited": "false",
            "damping": "0.0",
        },
    )
    ET.SubElement(
        belt_body,
        "inertial",
        {"pos": "0 0 0", "mass": "50.0", "diaginertia": "10 10 10"},
    )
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

    # Static brushed silver conveyor rails + frame.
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

    # Cardboard box stand + open red foam-lined case at (CASE_CENTER_X, CASE_CENTER_Y).
    # Keep cardboard box clear of the sliding conveyor belt (belt starts at x = 0.395).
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
    # Dark foam floor inside red case.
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
    wall_specs = [
        ("case_wall_px", f"{CASE_HALF_X:.4f} 0 {CASE_WALL_H/2:.4f}", f"{wall_t} {CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}"),
        ("case_wall_nx", f"{-CASE_HALF_X:.4f} 0 {CASE_WALL_H/2:.4f}", f"{wall_t} {CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}"),
        ("case_wall_py", f"0 {CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}", f"{CASE_HALF_X:.4f} {wall_t} {CASE_WALL_H/2:.4f}"),
        ("case_wall_ny", f"0 {-CASE_HALF_Y:.4f} {CASE_WALL_H/2:.4f}", f"{CASE_HALF_X:.4f} {wall_t} {CASE_WALL_H/2:.4f}"),
    ]
    for wname, wpos, wsize in wall_specs:
        ET.SubElement(
            case_body,
            "geom",
            {"name": wname, "type": "box", "pos": wpos, "size": wsize, "rgba": "0.84 0.18 0.08 1"},
        )

    # Spawn 4 diverse white hole saws (medium, narrow, wide, lying-down) + 4 yellow triangle distractors.
    # Spaced in time (~4.5s between saws so the arm finishes each drop-and-return cycle even at 10x speed).
    dt_spacing = 4.6
    y_step = max(0.55, dt_spacing * belt_speed_mps)
    y_first = max(0.62, 1.4 * belt_speed_mps + 0.45)
    holesaw_specs = [
        # (name, x, y, radius, half_height, lying_down)
        ("holesaw_1_med", 0.515, y_first + 0.0 * y_step, 0.021, 0.026, False),
        ("holesaw_2_narrow", 0.485, y_first + 1.0 * y_step, 0.015, 0.026, False),
        ("holesaw_3_wide", 0.540, y_first + 2.0 * y_step, 0.026, 0.025, False),
        ("holesaw_4_lying", 0.505, y_first + 3.0 * y_step, 0.018, 0.026, True),
    ]
    holesaw_names: List[str] = []
    for sname, sx, sy, rad, hh, lying in holesaw_specs:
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
        # Visual dark bore cap on top so it looks like a hollow hole saw.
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

    # Yellow triangular distractors interspersed BEFORE and BETWEEN the hole saws.
    distractor_specs = [
        ("yellow_tri_1", 0.505, max(0.35, y_first - 0.5 * y_step)),
        ("yellow_tri_2", 0.530, y_first + 0.5 * y_step),
        ("yellow_tri_3", 0.490, y_first + 1.5 * y_step),
        ("yellow_tri_4", 0.520, y_first + 2.5 * y_step),
    ]
    distractor_names: List[str] = []
    for dname, dx, dy in distractor_specs:
        distractor_names.append(dname)
        b = ET.SubElement(worldbody, "body", {"name": dname, "pos": f"{dx:.4f} {dy:.4f} {BELT_TOP_Z + 0.016:.4f}"})
        ET.SubElement(b, "freejoint", {"name": f"{dname}_free"})
        # 3-box triangle silhouette in bright yellow.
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

    # Position actuators for YAM joints 1..6 + finger slides 7..8 + velocity actuator for conveyor belt.
    # Torque limits & damping matched to hardware YAM DM4340 (j1-3) / DM4310 (j4-6) actuators.
    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    arm_gains = [
        ("joint1", 150, 4.5, 28),
        ("joint2", 150, 4.5, 28),
        ("joint3", 130, 4.0, 28),
        ("joint4", 80, 2.0, 10),
        ("joint5", 60, 1.5, 10),
        ("joint6", 50, 1.2, 10),
    ]
    for jname, kp, kv, flim in arm_gains:
        ET.SubElement(
            act,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": str(kp),
                "kv": str(kv),
                "forcerange": f"-{flim} {flim}",
            },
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
    ET.SubElement(
        act,
        "velocity",
        {
            "name": "act_belt_vel",
            "joint": "belt_slide",
            "kv": "800",
            "forcerange": "-500 500",
        },
    )

    xml_str = ET.tostring(root, encoding="unicode")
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


def _apply_policy_rig_cameras(
    root: ET.Element,
    *,
    belt_speed_mps: float,
    holesaw_names: Optional[List[str]] = None,
    distractor_names: Optional[List[str]] = None,
    max_seconds: float = 34.0,
) -> None:
    """Configure the 3-camera YAM Holesaw cell (overhead + left/right wrist) matching real demos."""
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
            # Bambu Lab cardboard box spans bare cardboard on +y and supports both halves of the open clamshell case on -y.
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
        # Add the open hinged right clamshell lid tray (matching real cell photos where saws land in either half).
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

    # Spawn hole saws continuously along the belt (exact 0.28 / 0.45 spacing at 0.06 m/s benchmark speed,
    # scaling smoothly at faster belt speeds so saw #1 remains reachable from cold home).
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

    for sname, sx, sy, rad, hh in (
        (("holesaw_5_med", 0.505, y_first + 4.0 * y_step, 0.021, 0.026),
         ("holesaw_6_wide", 0.520, y_first + 5.0 * y_step, 0.025, 0.025))
        if max_seconds >= 20.0 else ()
    ):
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

    for dname, dx, dy in (
        (("yellow_tri_5", 0.515, y_first + 4.5 * y_step),
         ("yellow_tri_6", 0.490, y_first + 5.5 * y_step))
        if max_seconds >= 20.0 else ()
    ):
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

    # 1) left_wrist_cam on the active arm's gripper body.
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

    # 2) overhead_cam calibrated to the real middle D435 camera.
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

    # 3) Parked right arm visual + right_wrist_cam.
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


def calibrate_sim_camera(model: mujoco.MjModel, data: mujoco.MjData) -> HolesawBeltCalib:
    """Calibrate ``HolesawBeltCalib`` using ONLY 4 belt-plane points (exact 4-point rig calib)."""
    mujoco.mj_forward(model, data)

    # 4 belt surface calibration points spanning the belt width and camera FOV.
    calib_xy = np.array(
        [
            [BELT_CENTER_X - 0.08, 0.50],
            [BELT_CENTER_X + 0.08, 0.50],
            [BELT_CENTER_X + 0.08, -0.08],
            [BELT_CENTER_X - 0.08, -0.08],
        ],
        dtype=np.float64,
    )
    calib_uv = np.array(
        [_project_world_point(model, data, "overhead_cam", np.array([x, y, BELT_TOP_Z])) for x, y in calib_xy],
        dtype=np.float64,
    )
    H, _ = cv2.findHomography(calib_uv, calib_xy)
    assert H is not None

    # Project the inset matte black belt polygon corners into overhead_cam pixels.
    inset = BELT_HALF_WIDTH - 0.015
    poly_world = [
        np.array([BELT_CENTER_X + inset, 0.72, BELT_TOP_Z]),
        np.array([BELT_CENTER_X + inset, -0.25, BELT_TOP_Z]),
        np.array([BELT_CENTER_X - inset, -0.25, BELT_TOP_Z]),
        np.array([BELT_CENTER_X - inset, 0.72, BELT_TOP_Z]),
    ]
    poly_px = tuple(
        (
            int(np.clip(round(u), 0, 639)),
            int(np.clip(round(v), 0, 479)),
        )
        for u, v in (_project_world_point(model, data, "overhead_cam", p) for p in poly_world)
    )

    # Compute exact upstream spawn/track pixel limits corresponding to y = +0.26m and y = +0.10m.
    u_spawn, _ = _project_world_point(model, data, "overhead_cam", np.array([BELT_CENTER_X, 0.24, BELT_TOP_Z]))
    u_track, _ = _project_world_point(model, data, "overhead_cam", np.array([BELT_CENTER_X, 0.10, BELT_TOP_Z]))

    return HolesawBeltCalib(
        homography=H,
        belt_poly=poly_px,
        u_spawn_max=float(np.clip(u_spawn, 220.0, 380.0)),
        u_track_max=float(np.clip(u_track, 380.0, 500.0)),
        x_bounds=(BELT_CENTER_X - 0.08, BELT_CENTER_X + 0.08),
        x_hover_default=BELT_CENTER_X,
        y_wait=0.06,
        y_wait_max=0.25,
        y_min_catch=-0.24,
        z_grasp=BELT_TOP_Z + 0.025,  # -0.027 m (equator of 50mm upright saws; lowers -4mm for lying saws)
        z_hover=0.095,
        z_lift=0.145,
        drop_center=(CASE_CENTER_X, CASE_CENTER_Y, 0.055),
    )


def _is_inside_red_case(pos: np.ndarray, *, case_center_y: float = CASE_CENTER_Y, clamshell: bool = False) -> bool:
    y_min = (case_center_y - 3.0 * CASE_HALF_Y + 0.005) if clamshell else (case_center_y - CASE_HALF_Y + 0.005)
    y_max = case_center_y + CASE_HALF_Y - 0.005
    return (
        abs(float(pos[0]) - CASE_CENTER_X) <= CASE_HALF_X - 0.005
        and y_min <= float(pos[1]) <= y_max
        and CASE_BOTTOM_Z - 0.015 <= float(pos[2]) <= CASE_BOTTOM_Z + 0.12
    )


def run_simulation(
    *,
    belt_speed_mps: float = 0.095,
    target_count: int = 3,
    max_seconds: float = 34.0,
    control_hz: float = 60.0,
    cam_hz: float = 30.0,
    out_video: Optional[Path] = None,
    video_fps: int = 15,
) -> Dict[str, Any]:
    """Run full closed-loop MuJoCo physics sim using ``HolesawConveyorController``."""
    model, holesaw_names, distractor_names = build_holesaw_sim_model(belt_speed_mps=belt_speed_mps)
    data = mujoco.MjData(model)

    calib = calibrate_sim_camera(model, data)
    ctrl = HolesawConveyorController(
        calib,
        target_count=target_count,
        lead_time_s=0.035,
        verify_grasp=True,
    )

    # Initialize YAM arm at ready hover pose with open gripper.
    ready_q7 = ctrl.ready_joints()
    arm_qids = [model.jnt_qposadr[model.joint(f"joint{i}").id] for i in range(1, 7)]
    j7_qid = model.jnt_qposadr[model.joint("joint7").id]
    j8_qid = model.jnt_qposadr[model.joint("joint8").id]
    for k, qid in enumerate(arm_qids):
        data.qpos[qid] = float(ready_q7[k])
        data.ctrl[k] = float(ready_q7[k])
    data.qpos[j7_qid] = FINGER_MAX_Q * float(ready_q7[6])
    data.qpos[j8_qid] = FINGER_MAX_Q * float(ready_q7[6])
    data.ctrl[6] = FINGER_MAX_Q * float(ready_q7[6])
    data.ctrl[7] = FINGER_MAX_Q * float(ready_q7[6])
    data.ctrl[8] = float(belt_speed_mps)
    # Start the belt and all items already moving steadily at belt_speed_mps (no t=0 startup impulse).
    belt_dof = model.jnt_dofadr[model.joint("belt_slide").id]
    data.qvel[belt_dof] = float(belt_speed_mps)
    for bname in holesaw_names + distractor_names:
        fj_id = model.joint(f"{bname}_free").id
        dof_adr = model.jnt_dofadr[fj_id]
        data.qvel[dof_adr + 1] = -float(belt_speed_mps)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=480, width=640)
    phys_dt = float(model.opt.timestep)
    ctrl_steps = max(1, int(round((1.0 / control_hz) / phys_dt)))
    cam_stride = max(1, int(round(control_hz / cam_hz)))
    vid_stride = max(1, int(round(control_hz / video_fps)))

    n_ticks = int(round(max_seconds * control_hz))
    frames_out: List[np.ndarray] = []
    max_ik_err_mm = 0.0
    distractor_min_dist = 10.0
    grasp_site_id = model.site("grasp_site").id
    distractor_bids = [model.body(n).id for n in distractor_names]
    holesaw_bids = [model.body(n).id for n in holesaw_names]

    last_ov_rgb: Optional[np.ndarray] = None
    done_t: Optional[float] = None

    try:
        for tick in range(n_ticks):
            t_sim = float(data.time)
            q_meas = np.array(
                [data.qpos[qid] for qid in arm_qids] + [0.5 * (data.qpos[j7_qid] + data.qpos[j8_qid]) / FINGER_MAX_Q],
                dtype=np.float64,
            )

            ov_rgb = None
            if tick % cam_stride == 0:
                renderer.update_scene(data, camera="overhead_cam")
                ov_rgb = renderer.render().copy()
                last_ov_rgb = ov_rgb

            q7_cmd, info = ctrl.step(t_sim, ov_rgb, q_meas)
            max_ik_err_mm = max(max_ik_err_mm, float(info["ik_pos_err_mm"]))

            # Apply safety-clamped actuator targets (identical to live rollout).
            delta = np.clip(q7_cmd[:6] - q_meas[:6], -0.14, 0.14)
            q6_safe = np.clip(q_meas[:6] + delta, YAM_JOINT_MIN, YAM_JOINT_MAX)
            g_safe = float(np.clip(q7_cmd[6], 0.0, 1.0))
            for k in range(6):
                data.ctrl[k] = float(q6_safe[k])
            data.ctrl[6] = FINGER_MAX_Q * g_safe
            data.ctrl[7] = FINGER_MAX_Q * g_safe
            data.ctrl[8] = float(belt_speed_mps)

            for _ in range(ctrl_steps):
                mujoco.mj_step(model, data)

            # Monitor clearance from every yellow distractor.
            p_grasp = data.site_xpos[grasp_site_id]
            for bid in distractor_bids:
                d_dist = float(np.linalg.norm(p_grasp - data.xpos[bid]))
                distractor_min_dist = min(distractor_min_dist, d_dist)

            if out_video is not None and tick % vid_stride == 0 and last_ov_rgb is not None:
                left_pane = draw_debug_overlay(last_ov_rgb, ctrl, t_sim, info)
                renderer.update_scene(data, camera="side_cam")
                right_pane = renderer.render().copy()
                cv2.putText(
                    right_pane,
                    f"MuJoCo 3D Physics | belt={belt_speed_mps:.3f}m/s | in_case={sum(_is_inside_red_case(data.xpos[b]) for b in holesaw_bids)}/{target_count}",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (250, 250, 250),
                    2,
                    cv2.LINE_AA,
                )
                frames_out.append(np.hstack([left_pane, right_pane]))

            if ctrl.phase == "DONE":
                if done_t is None:
                    done_t = t_sim
                elif t_sim - done_t >= 1.5:
                    # Settled for 1.5s after DONE.
                    break
    finally:
        renderer.close()

    # Final physical ground-truth check after release & settle.
    holesaws_in_case = [n for n, bid in zip(holesaw_names, holesaw_bids) if _is_inside_red_case(data.xpos[bid])]
    distractors_in_case = [n for n, bid in zip(distractor_names, distractor_bids) if _is_inside_red_case(data.xpos[bid])]
    holesaw_positions = {n: np.round(data.xpos[bid], 3).tolist() for n, bid in zip(holesaw_names, holesaw_bids)}

    if out_video is not None and frames_out:
        out_video.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames_out[0].shape[:2]
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(video_fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "24",
            str(out_video),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for fr in frames_out:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()

    return {
        "belt_speed_mps": belt_speed_mps,
        "sim_time_s": round(float(data.time), 2),
        "controller_phase": ctrl.phase,
        "controller_catches": ctrl.catches,
        "controller_misses": ctrl.misses,
        "physical_holesaws_in_case": holesaws_in_case,
        "physical_holesaws_count": len(holesaws_in_case),
        "physical_distractors_in_case": distractors_in_case,
        "distractor_min_clearance_m": round(distractor_min_dist, 3),
        "max_ik_err_mm": round(max_ik_err_mm, 2),
        "holesaw_final_positions": holesaw_positions,
        "success": len(holesaws_in_case) >= target_count and len(distractors_in_case) == 0,
        "out_video": str(out_video) if out_video else None,
    }


def _format_praxis_sim_frames(
    images_by_role: Dict[str, np.ndarray],
    camera_mapping: Dict[str, str],
    camera_shapes: Dict[str, Tuple[int, int]],
    *,
    letterbox: bool = False,
    crop_400: bool = False,
) -> Dict[str, np.ndarray]:
    """Format 640x480 sim renders: letterbox full 4:3 FoV for resize_with_padding checkpoints (Rho), apply the
    15 Hz Praxis 640x400 crop when ``crop_400=True``, or resize the full 640x480 FoV matching ``rollout_loop``."""
    from rollout_loop import _resize_with_pad

    formatted: Dict[str, np.ndarray] = {}
    for role, model_cam in camera_mapping.items():
        raw = np.asarray(images_by_role[role], dtype=np.uint8)
        target_h, target_w = camera_shapes[model_cam]
        if letterbox:
            formatted[model_cam] = _resize_with_pad(raw, int(target_w), int(target_h))
        else:
            if crop_400 and raw.shape[:2] == (480, 640) and (int(target_h), int(target_w)) != (360, 640):
                raw = raw[40:440, :]
            formatted[model_cam] = np.ascontiguousarray(
                cv2.resize(raw, (int(target_w), int(target_h)), interpolation=cv2.INTER_AREA)
            )
    return formatted


def _import_sim_host():
    """Import Orchestral's wall-clock ``SimHost`` from either ``orchestral.realtime`` or ``benchmark-py``."""
    try:
        from orchestral.realtime.host import SimHost

        return SimHost
    except ImportError:
        pass
    try:
        from orchestral.bench.realtime.sim_host import SimHost

        return SimHost
    except ImportError:
        import orchestral

        bench_src = Path(orchestral.__file__).resolve().parents[2] / "components" / "benchmark-py" / "src"
        if bench_src.is_dir():
            if str(bench_src) not in sys.path:
                sys.path.insert(0, str(bench_src))
            from orchestral.bench.realtime.sim_host import SimHost

            return SimHost
        raise


def run_policy_simulation(
    *,
    grant: Optional[Path] = None,
    deployment_id: Optional[str] = None,
    semantics_path: Optional[Path] = None,
    policy_adapter: Optional[str] = None,
    instruction: str = "Pick up the hole saws from the moving conveyor belt and place them in the red case",
    belt_speed_mps: float = 0.095,
    target_count: int = 3,
    max_seconds: float = 34.0,
    control_hz: Optional[float] = None,
    plan_rows: Optional[int] = None,
    prefetch_lead_steps: Optional[int] = None,
    no_committed_actions: bool = False,
    stream_observations: Optional[bool] = None,
    observation_encoding: str = "jpeg",
    noise_seed: Optional[int] = None,
    clock_mode: str = "lockstep",
    predict_delay: Optional[str] = None,
    out_video: Optional[Path] = None,
    video_fps: int = 15,
) -> Dict[str, Any]:
    """Run closed-loop MuJoCo physics sim driven by an Orchestral policy (local Grant or Deployment)."""
    if clock_mode not in ("lockstep", "realtime"):
        raise ValueError(f"clock_mode must be 'lockstep' or 'realtime', got {clock_mode!r}")
    import json
    from orchestral_session_bridge import (
        DECLARED_ADAPTER,
        GR00T_YAM_ADAPTER,
        PRAXIS_HOLESAW_BIMANUAL,
        SINGLE_ARM_IN_14,
        TEMPORAL_JOINT_ADAPTER,
        TOOL_POSE_ADAPTER,
        TOOL_POSE_MATRIX_ADAPTER,
        TOOL_POSE_QUAT_ADAPTER,
        OrchestralDirectHost,
        OrchestralSessionHost,
    )

    if (grant is None) == (deployment_id is None):
        raise ValueError("Pass exactly one of --grant or --deployment")

    if deployment_id is not None:
        stage_creds = Path.home() / ".orchestral" / "stage.json"
        if "ORC_CREDENTIALS_FILE" not in os.environ and stage_creds.is_file():
            os.environ["ORC_CREDENTIALS_FILE"] = str(stage_creds)
        os.environ.setdefault("ORCHESTRAL_BRIDGE_IPV4", "1")

    semantics = json.loads(semantics_path.read_text()) if semantics_path is not None else None
    checkpoint_uri = ""
    model_id = ""
    detected_family = None
    if deployment_id is not None:
        from managed_rollout import (
            declared_semantics,
            declares_tool_poses,
            policy_family,
            praxis_holesaw_bimanual,
        )
        from orchestral import Orchestral

        client = Orchestral()
        try:
            dep = client.deployments.get(deployment_id)
            model_id = dep.model_id or ""
            if semantics is None and callable(getattr(client._http, "post", None)):
                semantics = declared_semantics(client, dep)
            detected_family = "declared" if declares_tool_poses(semantics) else policy_family(model_id)
            checkpoint_uri = dep.checkpoint_uri or ""
        finally:
            client._http.close()

    from policy_resolver import dexmal_legacy_pi_joint1

    if (
        detected_family == "dexmal"
        and dexmal_legacy_pi_joint1(checkpoint_uri, model_id)
        and instruction == "Pick up the hole saws from the moving conveyor belt and place them in the red case"
    ):
        instruction = "Pick three hole saws from the moving conveyor belt and place them in the red case."

    if policy_adapter is None:
        if semantics is not None and (deployment_id is None or detected_family == "declared"):
            policy_adapter = DECLARED_ADAPTER
        elif detected_family is not None:
            from managed_rollout import praxis_holesaw_bimanual

            policy_adapter = {
                "gr00t": GR00T_YAM_ADAPTER,
                "flux3-action": TEMPORAL_JOINT_ADAPTER,
                "praxis1": PRAXIS_HOLESAW_BIMANUAL if praxis_holesaw_bimanual(checkpoint_uri) else TOOL_POSE_MATRIX_ADAPTER,
                "verne": TOOL_POSE_ADAPTER,
                "rho": TOOL_POSE_QUAT_ADAPTER,
                "aw0": SINGLE_ARM_IN_14,
                "pi05": "pi05_yam_red_cap",
                "declared": DECLARED_ADAPTER,
            }.get(detected_family, "identity")
        else:
            policy_adapter = "pi05_yam_red_cap"

    is_praxis = policy_adapter in {TOOL_POSE_MATRIX_ADAPTER, PRAXIS_HOLESAW_BIMANUAL} or detected_family == "praxis1"
    is_declared = policy_adapter == DECLARED_ADAPTER

    if grant is not None:
        host: OrchestralSessionHost = OrchestralDirectHost(
            grant=str(grant),
            instruction=instruction,
            observation_encoding=observation_encoding,
            policy_adapter=policy_adapter,
        )
    else:
        assert deployment_id is not None
        needs_timestamp = detected_family in {"isaac05", "verne"} or bool(
            isinstance(semantics, dict) and semantics.get("episode_time")
        )
        eff_encoding = (
            "jpeg"
            if needs_timestamp
            else ("h264" if observation_encoding == "jpeg" else observation_encoding)
        )
        host = OrchestralSessionHost(
            deployment_id=deployment_id,
            instruction=instruction,
            observation_encoding=eff_encoding,
            policy_adapter=policy_adapter,
            allow_camera_subset=(policy_adapter != "pi05_yam_red_cap"),
            camera_map=(semantics.get("camera_map") if is_declared and isinstance(semantics, dict) else None),
        )

    model, holesaw_names, distractor_names = build_holesaw_sim_model(
        belt_speed_mps=belt_speed_mps,
        include_wrist_mount=False,
        policy_rig_cameras=True,
        max_seconds=max_seconds,
    )
    data = mujoco.MjData(model)

    arm_qids = [model.jnt_qposadr[model.joint(f"joint{i}").id] for i in range(1, 7)]
    j7_qid = model.jnt_qposadr[model.joint("joint7").id]
    j8_qid = model.jnt_qposadr[model.joint("joint8").id]
    for k, qid in enumerate(arm_qids):
        data.qpos[qid] = float(POLICY_HOME_Q7[k])
        data.ctrl[k] = float(POLICY_HOME_Q7[k])
    data.qpos[j7_qid] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
    data.qpos[j8_qid] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
    data.ctrl[6] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
    data.ctrl[7] = FINGER_MAX_Q * float(POLICY_HOME_Q7[6])
    data.ctrl[8] = float(belt_speed_mps)

    belt_dof = model.jnt_dofadr[model.joint("belt_slide").id]
    data.qvel[belt_dof] = float(belt_speed_mps)
    for bname in holesaw_names + distractor_names:
        fj_id = model.joint(f"{bname}_free").id
        dof_adr = model.jnt_dofadr[fj_id]
        data.qvel[dof_adr + 1] = -float(belt_speed_mps)
    mujoco.mj_forward(model, data)

    role_to_sim_cam = {
        "top": "overhead_cam",
        "left": "left_wrist_cam",
        "right": "right_wrist_cam",
    }

    renderer = mujoco.Renderer(model, height=480, width=640)
    frames_out: List[np.ndarray] = []
    q_history: List[np.ndarray] = []
    chunks_requested = 0
    ik_truncated_chunks = 0
    ik_failures = 0

    try:
        identity = host.open()
        from chunk_fusion import ChunkPlan
        from gripper_aperture import command_gripper_aperture
        from managed_rollout import holesaw_declared_poses
        from policy_resolver import (
            ISAAC_PARKED_RIGHT_ARM,
            PARKED_RIGHT_ARM_FAMILIES,
            PRAXIS_MAX_OBSERVED_ROWS,
            build_yam_kinematics_and_conditioner,
            extract_semantics_contract,
            praxis_holesaw_recipe_bimanual,
            praxis_holesaw_single_arm as _is_praxis_sa,
            resolve_rollout_schedule,
        )
        from rollout_compare import count_grasps
        from rollout_loop import checked_chunk
        from temporal_joint_history import TemporalJointHistory

        fam = detected_family or ("declared" if policy_adapter == DECLARED_ADAPTER else "pi05")
        declared = None
        if policy_adapter == DECLARED_ADAPTER:
            assert semantics is not None, "--semantics JSON is required for declared_semantics policy_adapter"
            declared = holesaw_declared_poses(semantics, identity)

        bimanual_14 = fam in PARKED_RIGHT_ARM_FAMILIES and (identity["state_dim"], identity["action_dim"]) == (14, 14)
        state_padding = ISAAC_PARKED_RIGHT_ARM if bimanual_14 else None
        praxis_single_arm = is_praxis and _is_praxis_sa(checkpoint_uri) and identity["state_dim"] == 8
        praxis_recipe_bi = is_praxis and praxis_holesaw_recipe_bimanual(checkpoint_uri)
        praxis_ft = praxis_single_arm or praxis_recipe_bi

        sem_contract = extract_semantics_contract(
            semantics,
            declared=declared,
            family=fam,
            checkpoint_uri=checkpoint_uri,
            model_id=model_id,
        )
        joint1_offset = float(sem_contract["joint1_offset"])
        timestamp_obs = bool(sem_contract["episode_time"])
        image_fit = sem_contract["camera_fit"]
        letterbox_fit = image_fit == "pad"
        gripper_target_kind = sem_contract["gripper_target_kind"]
        committed_gripper_range = sem_contract["committed_gripper_range"]

        default_no_committed = (
            no_committed_actions
            or praxis_ft
            or (is_declared and "ee50" in checkpoint_uri.lower() and "rtc" not in checkpoint_uri.lower())
            or fam in {"dexmal", "dw05", "gr00t", "molmoact2", "aw0", "fastwam", "longwam", "rho", "dreamzero"}
        )
        worker_supports_rtc = (not default_no_committed) and host.supports_committed_actions()
        schedule = resolve_rollout_schedule(
            fam,
            identity,
            declared=declared,
            semantics=semantics,
            control_hz=control_hz,
            committed_actions=worker_supports_rtc,
            no_committed_actions=(not worker_supports_rtc),
            plan_rows=plan_rows,
            prefetch_lead_steps=prefetch_lead_steps,
            praxis_holesaw_ft=praxis_ft,
            policy_adapter=policy_adapter,
        )
        hz = schedule.control_hz
        use_committed = schedule.committed_actions
        eff_plan_rows = schedule.plan_rows
        lead = schedule.lead_steps
        fusion_mode = schedule.chunk_fusion
        blend_rows = schedule.fusion_rows

        pose_actions, joint_conditioner, temporal_history = build_yam_kinematics_and_conditioner(
            fam,
            identity,
            control_hz=hz,
            declared=declared,
            policy_adapter=policy_adapter,
            checkpoint_uri=checkpoint_uri,
            model_id=model_id,
            praxis_single_arm=praxis_single_arm,
            praxis_recipe_bimanual=praxis_recipe_bi,
            enable_joint_conditioner=True,
        )

        use_stream_obs = (
            (
                sem_contract["frame_stream"]
                if sem_contract["frame_stream"] is not None
                else (fam in {"longwam", "praxis1"} and not praxis_single_arm)
            )
            if stream_observations is None
            else bool(stream_observations)
        )

        phys_dt = float(model.opt.timestep)
        ctrl_steps = max(1, int(round((1.0 / hz) / phys_dt)))
        vid_stride = max(1, int(round(hz / video_fps)))
        n_ticks = int(round(max_seconds * hz))

        holesaw_bids = [model.body(n).id for n in holesaw_names]
        distractor_bids = [model.body(n).id for n in distractor_names]
        grasp_site_id = model.site("grasp_site").id
        distractor_min_dist = 10.0
        saw_min_dist = 10.0
        max_reach_x = -10.0
        min_belt_z = 10.0

        chunk_plan = (
            None if policy_adapter == "pi05_yam_red_cap"
            else ChunkPlan(fusion_mode, blend_rows=blend_rows, hold_gripper_rows=schedule.hold_gripper_rows)
        )
        queued: List[np.ndarray] = []
        queued_raw: List[np.ndarray] = []
        predict_latencies_ms: List[float] = []
        prev_q6_safe: Optional[np.ndarray] = None
        prev_g_safe: Optional[float] = None
        done_t: Optional[float] = None
        observed_since_predict = 0
        sim_start_time = float(data.time)
        host.begin_episode()
        realtime_metrics: Optional[Dict[str, Any]] = None

        if clock_mode == "realtime":
            if policy_adapter == "pi05_yam_red_cap":
                raise ValueError("--clock realtime for pi05 uses rtc_rollout; pass a session-backed policy adapter")
            import tempfile
            import time
            from holesaw_sim_env import HolesawSimEnv, ROLE_TO_RIG_CAMERA
            from launch_yaml_eval_molmoact import OrchestralSimRobotEnv, resolve_bimanual_execution_mask
            from orchestral.realtime.faults import DelayModel, rng_for
            import rollout_loop

            SimHost = _import_sim_host()
            cam_shapes_rt = dict(host.session.grant.io_spec.cameras)
            crop_400 = bool(
                is_praxis
                and not letterbox_fit
                and all((int(th), int(tw)) != (360, 640) for th, tw in cam_shapes_rt.values())
            )
            delay_spec = DelayModel.parse(predict_delay) if predict_delay else None
            delay_rng = rng_for(0 if noise_seed is None else noise_seed, "predict_delay")
            renderer.close()
            renderer = None  # type: ignore[assignment]

            class _SessionProxy:
                def __init__(self, inner: Any) -> None:
                    self._inner = inner
                    self.grant = inner.grant

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._inner, name)

                def predict(self, **kwargs: Any) -> Any:
                    nonlocal chunks_requested
                    t0 = time.monotonic()
                    resp = self._inner.predict(**kwargs)
                    if delay_spec is not None:
                        extra = delay_spec.sample(delay_rng)
                        if extra > 0:
                            time.sleep(extra)
                    predict_latencies_ms.append((time.monotonic() - t0) * 1000.0)
                    chunks_requested += 1
                    return resp

            sim_env = HolesawSimEnv(
                belt_speed_mps=belt_speed_mps,
                target_count=target_count,
                control_hz=hz,
                max_seconds=max_seconds,
                cameras=tuple(identity["camera_mapping"].keys()),
                crop_400=crop_400,
                instruction=instruction,
                out_video=out_video,
                video_fps=video_fps,
            )
            first_obs = sim_env.reset(seed=0)
            action_shape = (int(identity["action_horizon"]), int(identity["action_dim"]))
            bindings = {model_cam: ROLE_TO_RIG_CAMERA[role] for role, model_cam in identity["camera_mapping"].items()}
            wrapped_session = _SessionProxy(host.session)

            warm_cams = rollout_loop.frames_for_policy(
                first_obs["cameras"],
                host.session.grant.io_spec.cameras,
                bindings,
                image_fit="pad" if letterbox_fit else "stretch",
            )
            warm_hist_inputs = None
            if temporal_history is not None:
                warm_hist = TemporalJointHistory(identity["history_rows"])
                warm_hist.observe(warm_cams, first_obs["state"])
                warm_cams, warm_hist_inputs = warm_hist.inputs()
            _, warm_elapsed = checked_chunk(
                wrapped_session,
                warm_cams,
                first_obs["state"].copy(),
                instruction,
                episode_start=True,
                action_shape=action_shape,
                model_label=fam,
                pose_actions=pose_actions,
                matrix_policy=(fam == "praxis1"),
                observation_time=0.0 if timestamp_obs else None,
                max_plan_rows=eff_plan_rows,
                history_inputs=warm_hist_inputs,
                state_padding=state_padding,
                noise_seed=noise_seed,
                predict_timeout=45.0,
                joint1_offset=joint1_offset,
                joint_conditioner=joint_conditioner,
                committed_gripper_range=committed_gripper_range,
            )
            if callable(getattr(host.session, "new_episode", None)):
                host.session.new_episode()
            chunks_requested = 0
            predict_latencies_ms.clear()

            with tempfile.TemporaryDirectory(prefix="holesaw-simhost-") as sock_dir:
                sock_path = str(Path(sock_dir) / "sim.sock")
                sim_host = SimHost(
                    sim_env,
                    first_observation=first_obs,
                    control_hz=hz,
                    action_dim=sim_env.action_dim,
                    hold_action=lambda last: sim_env.realtime_hold_action(last, sim_env.action_dim),
                    max_ticks=n_ticks,
                    socket_path=sock_path,
                    prompt=instruction,
                )
                sim_host.start()
                robot_env = OrchestralSimRobotEnv(
                    sock_path,
                    bimanual=True,
                    is_finished=lambda: sim_host.wait_finished(0.0),
                )
                try:
                    mask = resolve_bimanual_execution_mask(
                        bimanual=True,
                        active_arm_side="left",
                        execution_mode="active_arm_hold",
                        both_arm_max_delta=([0.5] * 6 + [1.0]) * 2,
                    )
                    robot_env.align_tick()
                    try:
                        rollout_loop.run(
                            robot_env,
                            wrapped_session,
                            mask,
                            seconds=max_seconds + 2.0,
                            instruction=instruction,
                            shadow=False,
                            lead_steps=lead,
                            camera_bindings=bindings,
                            history_offsets=(),
                            control_hz=hz,
                            action_shape=action_shape,
                            model_label=fam,
                            pose_actions=pose_actions,
                            matrix_policy=(fam == "praxis1"),
                            timestamp_observations=timestamp_obs,
                            max_plan_rows=eff_plan_rows,
                            temporal_history=temporal_history,
                            chunk_fusion=fusion_mode,
                            fusion_rows=blend_rows,
                            hold_gripper_rows=schedule.hold_gripper_rows,
                            state_padding=state_padding,
                            committed_actions=use_committed,
                            stream_observations=use_stream_obs,
                            max_observed_rows=PRAXIS_MAX_OBSERVED_ROWS if is_praxis else None,
                            noise_seed=noise_seed,
                            predict_timeout=15.0,
                            max_prediction_failures=3,
                            command_substeps=1,
                            joint1_offset=joint1_offset,
                            initial_call_ms=warm_elapsed * 1000.0,
                            image_fit=image_fit,
                            joint_conditioner=joint_conditioner,
                            gripper_target_kind=gripper_target_kind,
                            committed_gripper_range=committed_gripper_range,
                        )
                    except KeyboardInterrupt:
                        pass
                finally:
                    robot_env.close()
                    realtime_metrics = sim_host.stop()
                    sim_env.close()
            data = sim_env.data
            q_history = list(sim_env.q_history)
            diag = sim_env.success_diagnostics
            max_reach_x = float(diag.get("max_reach_x_m", max_reach_x))
            min_belt_z = float(diag["min_belt_z_m"]) if diag.get("min_belt_z_m") is not None else min_belt_z
            saw_min_dist = float(diag.get("saw_min_dist_m", saw_min_dist))
            distractor_min_dist = float(diag.get("distractor_min_clearance_m", distractor_min_dist))
            n_ticks = 0  # skip lockstep loop below

        for tick in range(n_ticks):
            t_sim = float(data.time)
            q_meas = np.array(
                [data.qpos[qid] for qid in arm_qids]
                + [float(np.clip(0.5 * (data.qpos[j7_qid] + data.qpos[j8_qid]) / FINGER_MAX_Q, 0.0, 1.0))],
                dtype=np.float32,
            )
            q_history.append(q_meas.copy())

            if temporal_history is not None:
                images_tick = {}
                for role in identity["camera_mapping"]:
                    renderer.update_scene(data, camera=role_to_sim_cam[role])
                    images_tick[role] = renderer.render().copy()
                cam_shapes = dict(host.session.grant.io_spec.cameras)
                formatted_tick = _format_praxis_sim_frames(
                    images_tick,
                    identity["camera_mapping"],
                    cam_shapes,
                    letterbox=letterbox_fit,
                    crop_400=is_praxis,
                )
                temporal_history.observe(formatted_tick, q_meas)

            queued_len = len(chunk_plan) if chunk_plan is not None else len(queued)
            if queued_len <= lead:
                images = {}
                for role in identity["camera_mapping"]:
                    renderer.update_scene(data, camera=role_to_sim_cam[role])
                    images[role] = renderer.render().copy()

                chunks_requested += 1
                if policy_adapter == "pi05_yam_red_cap":
                    kept_prefix = (
                        np.asarray(queued_raw, dtype=np.float32) if (use_committed and len(queued_raw) > 0) else None
                    )
                    t_req = float(os.times().elapsed)
                    pred = host.act(
                        images,
                        q_meas,
                        instruction=instruction,
                        noise_seed=noise_seed,
                        committed_actions=kept_prefix,
                    )
                    predict_latencies_ms.append((float(os.times().elapsed) - t_req) * 1000.0)
                    raw_rows = np.asarray(pred["actions"], dtype=np.float32)[:eff_plan_rows]
                    rows = raw_rows
                    if joint_conditioner is not None and len(rows):
                        rows = joint_conditioner.condition(
                            rows,
                            q_meas,
                            prefix_len=0 if kept_prefix is None else len(kept_prefix),
                            episode_start=(chunks_requested == 1),
                            project_z=True,
                        )
                    queued_raw = [row for row in raw_rows]
                    queued = [row for row in rows]
                else:
                    assert chunk_plan is not None
                    cam_shapes = dict(host.session.grant.io_spec.cameras)
                    policy_cams = _format_praxis_sim_frames(
                        images,
                        identity["camera_mapping"],
                        cam_shapes,
                        letterbox=letterbox_fit,
                        crop_400=is_praxis,
                    )
                    history_inputs = None
                    if temporal_history is not None:
                        policy_cams, history_inputs = temporal_history.inputs()
                    kept_prefix = chunk_plan.committed_actions() if (use_committed and len(chunk_plan) > 0) else None
                    req_slot = chunk_plan.slot
                    action_shape = (int(identity["action_horizon"]), int(identity["action_dim"]))
                    call_timeout = 45.0 if chunks_requested <= 2 else 15.0
                    for _attempt in range(3 if chunks_requested <= 2 else 1):
                        try:
                            solved_chunk, elapsed_s = checked_chunk(
                                host.session,
                                policy_cams,
                                q_meas.copy(),
                                instruction,
                                episode_start=(chunks_requested == 1),
                                action_shape=action_shape,
                                model_label=fam,
                                pose_actions=pose_actions,
                                matrix_policy=(fam == "praxis1"),
                                observation_time=(t_sim - sim_start_time) if timestamp_obs else None,
                                max_plan_rows=eff_plan_rows,
                                history_inputs=history_inputs,
                                prediction_id=chunks_requested,
                                state_padding=state_padding,
                                committed_actions=kept_prefix,
                                noise_seed=noise_seed,
                                predict_timeout=call_timeout,
                                joint1_offset=joint1_offset,
                                joint_conditioner=joint_conditioner,
                                committed_gripper_range=committed_gripper_range,
                            )
                            break
                        except Exception:
                            if _attempt == 2 or chunks_requested > 2:
                                raise
                    predict_latencies_ms.append(elapsed_s * 1000.0)
                    observed_since_predict = 0
                    if len(solved_chunk) == 0:
                        ik_failures += 1
                    else:
                        if pose_actions is not None and len(solved_chunk) < eff_plan_rows:
                            ik_truncated_chunks += 1
                        chunk_plan.add(solved_chunk, req_slot)
            elif use_stream_obs and chunk_plan is not None and (not is_praxis or observed_since_predict < 19):
                images = {}
                for role in identity["camera_mapping"]:
                    renderer.update_scene(data, camera=role_to_sim_cam[role])
                    images[role] = renderer.render().copy()
                cam_shapes = dict(host.session.grant.io_spec.cameras)
                obs_cams = _format_praxis_sim_frames(
                    images,
                    identity["camera_mapping"],
                    cam_shapes,
                    letterbox=letterbox_fit,
                    crop_400=is_praxis,
                )
                obs_state = pose_actions.state(q_meas, matrix_policy=(fam == "praxis1")) if pose_actions else q_meas.copy()
                if joint1_offset and pose_actions is None:
                    obs_state[0] += joint1_offset
                host.session.observe(
                    cameras=obs_cams,
                    state=obs_state,
                    instruction=instruction,
                )
                observed_since_predict += 1

            if chunk_plan is not None:
                q7_cmd = chunk_plan.pop()[1] if len(chunk_plan) else q_meas
            else:
                if queued_raw:
                    queued_raw.pop(0)
                q7_cmd = queued.pop(0) if queued else q_meas
            # Apply the live rollout's 0.5 rad encoder-lead delta cap + joint limits.
            delta = np.clip(q7_cmd[:6] - q_meas[:6], -0.5, 0.5)
            q6_safe = np.clip(q_meas[:6] + delta, YAM_JOINT_MIN, YAM_JOINT_MAX)
            g_safe = float(np.clip(command_gripper_aperture(q7_cmd[6], fam, target_kind=gripper_target_kind), 0.0, 1.0))
            if temporal_history is not None:
                temporal_history.commanded(np.r_[q6_safe, g_safe].astype(np.float32))
            data.ctrl[8] = float(belt_speed_mps)

            substeps = max(1, round(60.0 / hz))
            steps_per_sub = max(1, ctrl_steps // substeps)
            rem_steps = ctrl_steps
            for sub_i in range(1, substeps + 1):
                alpha = sub_i / substeps
                q6_sub = q6_safe if prev_q6_safe is None else ((1.0 - alpha) * prev_q6_safe + alpha * q6_safe)
                g_sub = g_safe if prev_g_safe is None else ((1.0 - alpha) * prev_g_safe + alpha * g_safe)
                for k in range(6):
                    data.ctrl[k] = float(q6_sub[k])
                data.ctrl[6] = FINGER_MAX_Q * float(g_sub)
                data.ctrl[7] = FINGER_MAX_Q * float(g_sub)
                n_s = rem_steps if sub_i == substeps else min(steps_per_sub, rem_steps)
                for _ in range(n_s):
                    mujoco.mj_step(model, data)
                rem_steps -= n_s
            prev_q6_safe = q6_safe.copy()
            prev_g_safe = float(g_safe)

            p_grasp = data.site_xpos[grasp_site_id]
            max_reach_x = max(max_reach_x, float(p_grasp[0]))
            if p_grasp[0] > 0.36:
                min_belt_z = min(min_belt_z, float(p_grasp[2]))
            for bid in holesaw_bids:
                saw_min_dist = min(saw_min_dist, float(np.linalg.norm(p_grasp - data.xpos[bid])))
            for bid in distractor_bids:
                distractor_min_dist = min(distractor_min_dist, float(np.linalg.norm(p_grasp - data.xpos[bid])))

            in_case_now = sum(
                _is_inside_red_case(data.xpos[b], case_center_y=POLICY_CASE_CENTER_Y, clamshell=True)
                for b in holesaw_bids
            )

            if out_video is not None and tick % vid_stride == 0:
                panes = []
                for cname, title in (
                    ("overhead_cam", f"overhead t={t_sim:.1f}s chunks={chunks_requested}"),
                    ("left_wrist_cam", f"left_wrist grip={g_safe:.2f} q0={q_meas[0]:+.2f}"),
                    ("side_cam", f"physics in_case={in_case_now}/{target_count}"),
                ):
                    renderer.update_scene(data, camera=cname)
                    im = renderer.render().copy()
                    cv2.putText(im, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 180), 2, cv2.LINE_AA)
                    panes.append(im)
                frames_out.append(np.hstack(panes))

            if in_case_now >= target_count and g_safe > 0.6:
                if done_t is None:
                    done_t = t_sim
                elif t_sim - done_t >= 1.5:
                    break
    finally:
        if renderer is not None:
            renderer.close()
        host.close()

    holesaws_in_case = [
        n for n, bid in zip(holesaw_names, holesaw_bids)
        if _is_inside_red_case(data.xpos[bid], case_center_y=POLICY_CASE_CENTER_Y, clamshell=True)
    ]
    distractors_in_case = [
        n for n, bid in zip(distractor_names, distractor_bids)
        if _is_inside_red_case(data.xpos[bid], case_center_y=POLICY_CASE_CENTER_Y, clamshell=True)
    ]
    holesaw_positions = {n: np.round(data.xpos[bid], 3).tolist() for n, bid in zip(holesaw_names, holesaw_bids)}
    q_arr = np.asarray(q_history)

    if out_video is not None and frames_out:
        out_video.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames_out[0].shape[:2]
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(video_fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
            str(out_video),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for fr in frames_out:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()

    return {
        "family": fam,
        "policy_adapter": policy_adapter,
        "control_hz": hz,
        "committed_actions": use_committed,
        "lead_steps": lead,
        "sim_time_s": round(float(data.time), 2),
        "chunks_requested": chunks_requested,
        "median_predict_ms": round(float(np.median(predict_latencies_ms)), 1) if predict_latencies_ms else None,
        "ik_truncated_chunks": ik_truncated_chunks,
        "ik_failures": ik_failures,
        "grasps": int(count_grasps(q_arr[:, 6])) if len(q_arr) else 0,
        "max_reach_x_m": round(max_reach_x, 3),
        "min_belt_z_m": round(min_belt_z, 3) if min_belt_z < 9.0 else None,
        "saw_min_dist_m": round(saw_min_dist, 3),
        "q_min": np.round(q_arr.min(axis=0), 3).tolist() if len(q_arr) else [],
        "q_max": np.round(q_arr.max(axis=0), 3).tolist() if len(q_arr) else [],
        "physical_holesaws_in_case": holesaws_in_case,
        "physical_holesaws_count": len(holesaws_in_case),
        "physical_distractors_in_case": distractors_in_case,
        "distractor_min_clearance_m": round(distractor_min_dist, 3),
        "holesaw_final_positions": holesaw_positions,
        "realtime": realtime_metrics,
        "success": len(holesaws_in_case) >= target_count and len(distractors_in_case) == 0,
        "out_video": str(out_video) if out_video else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Closed-loop MuJoCo sim evaluation of Holesaw controller or Orchestral policy")
    p.add_argument("--belt-speed", type=float, default=0.095, help="Conveyor belt speed in m/s")
    p.add_argument("--target-count", type=int, default=3, help="Number of hole saws to catch and place")
    p.add_argument("--cam-hz", type=float, default=30.0, help="Simulated overhead camera FPS (30 or 60)")
    p.add_argument("--max-seconds", type=float, default=34.0)
    p.add_argument("--out-video", type=Path, default=None)
    p.add_argument("--grant", type=Path, default=None, help="Local Orchestral Worker Grant file")
    p.add_argument("--deployment", type=str, default=None, help="Managed Orchestral Deployment ID")
    p.add_argument("--semantics", type=Path, default=None, help="Local declared tool-pose semantics JSON")
    p.add_argument("--policy-adapter", type=str, default=None, help="Override policy adapter")
    p.add_argument("--control-hz", type=float, default=None, help="Policy control rate in Hz")
    p.add_argument("--plan-rows", type=int, default=None, help="Rows executed per chunk")
    p.add_argument("--prefetch-lead-steps", type=int, default=None, help="Committed prefix lead steps")
    p.add_argument("--no-committed-actions", action="store_true", help="Disable committed actions")
    p.add_argument("--noise-seed", type=int, default=None, help="Optional fixed noise seed per prediction")
    p.add_argument(
        "--clock",
        choices=("lockstep", "realtime"),
        default="lockstep",
        help="Simulator clock mode: lockstep (freeze sim during predict) or realtime (orchestral SimHost + rollout_loop)",
    )
    p.add_argument(
        "--predict-delay",
        type=str,
        default=None,
        help="Optional orchestral.realtime.faults.DelayModel spec in realtime mode (e.g. 'base=280ms,std=15ms')",
    )
    args = p.parse_args()
    if args.grant is not None or args.deployment is not None:
        res = run_policy_simulation(
            grant=args.grant,
            deployment_id=args.deployment,
            semantics_path=args.semantics,
            policy_adapter=args.policy_adapter,
            belt_speed_mps=args.belt_speed,
            target_count=args.target_count,
            max_seconds=args.max_seconds,
            control_hz=args.control_hz,
            plan_rows=args.plan_rows,
            prefetch_lead_steps=args.prefetch_lead_steps,
            no_committed_actions=args.no_committed_actions,
            noise_seed=args.noise_seed,
            clock_mode=args.clock,
            predict_delay=args.predict_delay,
            out_video=args.out_video,
        )
        print(res)
        if not res["success"]:
            sys.exit(1)
        return
    res = run_simulation(
        belt_speed_mps=args.belt_speed,
        target_count=args.target_count,
        cam_hz=args.cam_hz,
        max_seconds=args.max_seconds,
        out_video=args.out_video,
    )
    print(res)
    if not res["success"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
