"""Drive a tool-pose checkpoint from its declared semantics (Orchestral ``io_spec.semantics``, version 1).

A checkpoint that returns tool poses declares what each value means: a tool position and a tool
rotation (in a stated encoding) of a named tool frame, a gripper with its open and closed values, and
padding. A tool frame is a link of a robot description, pinned by the file's sha256, moved by a fixed
``xyz``/``rpy`` offset and expressed in a base link. This module turns such a declaration into this rig's
joint commands with the MuJoCo kinematics of ``tool_pose_actions.py``, so a checkpoint needs no
family-specific code here. The vocabulary is ``specs/2026-11-22-action-semantics-contract`` in
Orchestral; Orchestral's SDK converts joint-space checkpoints and leaves tool poses to the robot client.

    poses = DeclaredToolPoses(semantics, state_dim=7, action_shape=(32, 10),
                              descriptions=CONFIGS, joint_names=JOINTS, max_joint_step_rad=0.12)
    state = poses.state(measured)              # the model's state for [joint1..6, gripper]
    joints = poses.actions(chunk, measured)    # (<= K, 7) joint targets and gripper, this rig's convention
    prefix = poses.committed(queued_joints)    # queued joint commands as the model's own rows
"""
from __future__ import annotations

import hashlib
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

#: Width of each tool rotation encoding. All describe R_base_tool, the tool frame's orientation in its base.
ROTATION_WIDTHS = {"axis_angle": 3, "matrix_rows": 6, "matrix": 9, "quaternion_wxyz": 4, "quaternion_xyzw": 4}
_TOOL_BODY = "declared_tool"


def _quaternions(rotations):
    """Rotation matrices ``(N, 3, 3)`` to unit quaternions ``(N, 4)`` as ``w, x, y, z`` with ``w >= 0``."""
    r = np.asarray(rotations, dtype=np.float64)
    from _fast_tool_ik import mats_to_quats_wxyz_fast

    fast_q = mats_to_quats_wxyz_fast(r, canonical_hemisphere=True)
    if fast_q is not None:
        return fast_q
    trace = np.trace(r, axis1=1, axis2=2)
    # The largest of 1 + trace and 1 + 2 R_ii - trace picks the numerically stable branch (Shepperd).
    candidates = np.stack([1 + trace, *(1 + 2 * r[:, i, i] - trace for i in range(3))], axis=1)
    q = np.empty((len(r), 4))
    for n, (m, branch) in enumerate(zip(r, np.argmax(candidates, axis=1))):
        s = 2 * np.sqrt(candidates[n, branch])
        if branch == 0:
            q[n] = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif branch == 1:
            q[n] = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif branch == 2:
            q[n] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
        else:
            q[n] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    return q * np.where(q[:, :1] < 0, -1.0, 1.0)


def encode_rotations(rotations, encoding):
    """Rotation matrices ``(N, 3, 3)`` as rows of a declared encoding."""
    r = np.asarray(rotations, dtype=np.float64)
    if encoding == "matrix_rows":
        return r[:, :2].reshape(len(r), 6)
    if encoding == "matrix":
        return r.reshape(len(r), 9)
    q = _quaternions(r)
    if encoding == "quaternion_wxyz":
        return q
    if encoding == "quaternion_xyzw":
        return q[:, [1, 2, 3, 0]]
    if encoding == "axis_angle":
        norm = np.linalg.norm(q[:, 1:], axis=1, keepdims=True)
        return q[:, 1:] * np.where(norm > 1e-12, 2 * np.arctan2(norm, q[:, :1]) / np.maximum(norm, 1e-12), 2.0)
    raise ValueError(f"unknown rotation encoding {encoding!r}")


def decode_rotations(values, encoding):
    """Rows of a declared encoding to the nearest rotation matrices ``(N, 3, 3)``."""
    v = np.asarray(values, dtype=np.float64)
    if encoding == "matrix_rows":
        norms0 = np.linalg.norm(v[:, :3], axis=1, keepdims=True)
        if np.any(norms0 < 1e-6):
            raise ValueError(f"Degenerate rotation row in {encoding}")
        first = v[:, :3] / norms0
        second = v[:, 3:6] - np.sum(first * v[:, 3:6], axis=1, keepdims=True) * first
        norms1 = np.linalg.norm(second, axis=1, keepdims=True)
        if np.any(norms1 < 1e-6):
            raise ValueError(f"Degenerate second rotation row in {encoding}")
        second /= norms1
        return np.stack([first, second, np.cross(first, second)], axis=1)
    if encoding == "matrix":
        matrices = v.reshape(-1, 3, 3)
        bad = (np.linalg.det(matrices) <= 0) | (
            np.abs(matrices @ matrices.transpose(0, 2, 1) - np.eye(3)).max((1, 2)) > 0.05
        )
        if bad.any():
            raise ValueError(f"Invalid rotation matrix in tool action row {int(np.argmax(bad))}")
        u, _, vt = np.linalg.svd(matrices)
        u[:, :, 2] *= np.where(np.linalg.det(u @ vt) < 0, -1.0, 1.0)[:, None]
        return u @ vt
    if encoding == "axis_angle":
        angle = np.linalg.norm(v, axis=1)
        x, y, z = (v / np.maximum(angle, 1e-12)[:, None]).T
        zero = np.zeros_like(x)
        k = np.stack([np.stack([zero, -z, y], 1), np.stack([z, zero, -x], 1), np.stack([-y, x, zero], 1)], 1)
        return np.eye(3) + np.sin(angle)[:, None, None] * k + (1 - np.cos(angle))[:, None, None] * (k @ k)
    if encoding in ("quaternion_wxyz", "quaternion_xyzw"):
        q = v if encoding == "quaternion_wxyz" else v[:, [3, 0, 1, 2]]
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        bad_q = np.abs(norms[:, 0] - 1.0) > 0.1
        if bad_q.any():
            raise ValueError(f"Invalid quaternion in tool action row {int(np.argmax(bad_q))}")
        w, x, y, z = (q / norms).T
        return np.stack([
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1),
        ], axis=1)
    raise ValueError(f"unknown rotation encoding {encoding!r}")


def _description(digest, descriptions):
    """The robot description file among ``descriptions`` (files or directories of .urdf) with this sha256."""
    candidates = []
    for entry in map(Path, descriptions):
        candidates += sorted(entry.glob("*.urdf")) if entry.is_dir() else [entry]
    for path in candidates:
        if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return path
    raise ValueError(f"no robot description with sha256 {digest} among {[str(p) for p in candidates]}")


def tool_kinematics(frame, *, descriptions, joint_names, max_joint_step_rad, first_row_max_step_rad=None,
                    joint_limit_margin_rad=0.0, accept_norm=None, sub_stop_accept_norm=None,
                    position_tolerance=None, rotation_tolerance=None, step_regularization=0.0,
                    rotation_smooth_passes=0, pose_smooth_passes=0, joint_smooth_passes=0,
                    grasp_close_dwell_s=0.0, grasp_close_z_ceiling=None, control_hz=15.0,
                    joint_bounds=None, base_rotation=None, base_translation=None):
    """``ToolPoseActions`` whose tool body is exactly the declared tool frame.

    The description must be byte-identical to the declared one. Its visual and collision geometry is
    dropped (kinematics only), and the tool frame is added as a link fixed to ``link`` at ``xyz``/``rpy``.
    ``joint_limit_margin_rad`` widens each driven joint's limits; recorded commands go slightly past them.
    ``joint_bounds`` intersects named joints with cell-specific ``(lower, upper)`` limits (e.g. camera masts).
    ``first_row_max_step_rad`` lets row 0 lead the measured joints by more than later rows step.
    """
    from tool_pose_actions import ToolPoseActions

    root = ET.fromstring(_description(frame["urdf_sha256"], descriptions).read_bytes())
    links = {link.get("name") for link in root.iter("link")}
    if frame["link"] not in links or frame["base_link"] not in links or _TOOL_BODY in links:
        raise ValueError(f"the robot description has no links {frame['base_link']!r} and {frame['link']!r}")
    for link in root.iter("link"):
        for geometry in [*link.findall("visual"), *link.findall("collision")]:
            link.remove(geometry)
    for joint in root.iter("joint"):
        limit = joint.find("limit")
        if joint.get("name") in joint_names and limit is not None and joint_limit_margin_rad:
            for bound, sign in (("lower", -1), ("upper", 1)):
                limit.set(bound, repr(float(limit.get(bound)) + sign * joint_limit_margin_rad))
    ET.SubElement(root, "link", name=_TOOL_BODY)
    joint = ET.SubElement(root, "joint", name=f"{frame['link']}_to_{_TOOL_BODY}", type="fixed")
    ET.SubElement(joint, "parent", link=frame["link"])
    ET.SubElement(joint, "child", link=_TOOL_BODY)
    ET.SubElement(joint, "origin", xyz=" ".join(map(repr, map(float, frame["xyz"]))),
                  rpy=" ".join(map(repr, map(float, frame["rpy"]))))
    with tempfile.NamedTemporaryFile("wb", suffix=".urdf", delete=False) as file:
        file.write(ET.tostring(root))
    try:
        kinematics = ToolPoseActions(model_path=file.name, base_body=frame["base_link"], tool_body=_TOOL_BODY,
                                     joint_names=joint_names, max_joint_step_rad=max_joint_step_rad,
                                     control_hz=control_hz, base_rotation=base_rotation,
                                     base_translation=base_translation)
        kinematics.first_row_max_step_rad = first_row_max_step_rad
        if accept_norm is not None:  # a solve is accepted within this many position/rotation tolerances
            kinematics.accept_norm = accept_norm
        if sub_stop_accept_norm is not None:
            kinematics.sub_stop_accept_norm = sub_stop_accept_norm
        if position_tolerance is not None:
            kinematics.position_tolerance = float(position_tolerance)
        if rotation_tolerance is not None:
            kinematics.rotation_tolerance = float(rotation_tolerance)
        kinematics.step_regularization = float(step_regularization)
        kinematics.rotation_smooth_passes = int(rotation_smooth_passes)
        kinematics.pose_smooth_passes = int(pose_smooth_passes)
        kinematics.joint_smooth_passes = int(joint_smooth_passes)
        kinematics.grasp_close_dwell_s = float(grasp_close_dwell_s)
        if grasp_close_z_ceiling is not None:
            kinematics.grasp_close_z_ceiling = float(grasp_close_z_ceiling)
        if joint_bounds:
            name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
            for name, (low, high) in joint_bounds.items():
                if name not in name_to_idx:
                    raise ValueError(f"joint_bounds names unknown joint {name!r}")
                idx = name_to_idx[name]
                lo = max(float(kinematics.lower[idx]), float(low))
                hi = min(float(kinematics.upper[idx]), float(high))
                if lo >= hi:
                    raise ValueError(f"joint_bounds for {name!r} leaves an empty range [{lo}, {hi}]")
                kinematics.lower[idx], kinematics.upper[idx] = lo, hi
        return kinematics
    finally:
        Path(file.name).unlink()


def guard_forward_workspace(canonical, bounds, *, forward_sign=-1.0):
    """Project out-of-sector / behind-column canonical ``(N, 10)`` tool poses into a cell's safe sector."""
    if not bounds or len(canonical) == 0:
        return canonical
    out = canonical.copy()
    pos = out[:, :3]
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]
    max_z = bounds.get("max_z")
    ramp = bounds.get("min_x_ramp")  # ((z0, x0), (z1, x1))
    azimuth = bounds.get("azimuth_bounds")  # (theta_min, theta_max)
    min_r = float(bounds.get("azimuth_min_radius", 0.065))
    heading_slack = float(bounds.get("heading_slack_rad", 0.30))
    sign = float(bounds.get("forward_z_sign", forward_sign))

    if max_z is not None:
        np.minimum(z, float(max_z), out=z)
    if ramp is not None:
        (z0, x0), (z1, x1) = ramp
        alpha = np.clip((z - z0) / max(z1 - z0, 1e-6), 0.0, 1.0)
        np.maximum(x, x0 + alpha * (x1 - x0), out=x)
    if azimuth is not None:
        theta_min, theta_max = float(azimuth[0]), float(azimuth[1])
        r_xy = np.hypot(x, y)
        far = r_xy > min_r
        if np.any(far):
            theta = np.arctan2(y[far], x[far])
            theta_c = np.clip(theta, theta_min, theta_max)
            changed = np.abs(theta_c - theta) > 1e-6
            if np.any(changed):
                far_idx = np.flatnonzero(far)[changed]
                tc = theta_c[changed]
                rc = r_xy[far_idx]
                x[far_idx] = rc * np.cos(tc)
                y[far_idx] = rc * np.sin(tc)
        rots = decode_rotations(out[:, 3:9], "matrix_rows")
        fwd_x = sign * rots[:, 0, 2]
        fwd_y = sign * rots[:, 1, 2]
        fwd_h = np.hypot(fwd_x, fwd_y)
        horiz = fwd_h > 0.25
        if np.any(horiz):
            psi = np.arctan2(fwd_y[horiz], fwd_x[horiz])
            psi_c = np.clip(psi, theta_min - heading_slack, theta_max + heading_slack)
            dtheta = (psi_c - psi) * np.minimum(1.0, (fwd_h[horiz] - 0.25) / 0.25)
            rot_changed = np.abs(dtheta) > 1e-6
            if np.any(rot_changed):
                h_idx = np.flatnonzero(horiz)[rot_changed]
                dt = dtheta[rot_changed]
                c = np.cos(dt)
                s = np.sin(dt)
                r_sub = rots[h_idx]
                r0_new = c[:, None] * r_sub[:, 0, :] - s[:, None] * r_sub[:, 1, :]
                r1_new = s[:, None] * r_sub[:, 0, :] + c[:, None] * r_sub[:, 1, :]
                rots[h_idx, 0, :] = r0_new
                rots[h_idx, 1, :] = r1_new
                out[:, 3:9] = encode_rotations(rots, "matrix_rows")
    return out


class DeclaredToolPoses:
    """One limb's joints to and from a checkpoint's declared tool-pose state and action rows.

    ``group`` names the limb when the checkpoint declares more than one. ``robot_gripper`` is this rig's
    ``(open, closed)`` aperture values; ``gripper_tolerance`` is how far outside its declared range a
    predicted gripper value may land before it is refused (values within it are clipped). The robot's
    state is ``[joint1..6, gripper]`` in this rig's convention, as ``tool_pose_actions`` expects.
    """

    def __init__(self, semantics, *, state_dim, action_shape, descriptions, joint_names, max_joint_step_rad,
                 first_row_max_step_rad=None, joint_limit_margin_rad=0.0, accept_norm=None,
                 sub_stop_accept_norm=None, position_tolerance=None, rotation_tolerance=None,
                 step_regularization=0.0, rotation_smooth_passes=0, pose_smooth_passes=0,
                 joint_smooth_passes=0, grasp_close_dwell_s=0.0, grasp_close_z_ceiling=None,
                 joint_bounds=None, workspace_bounds=None, group=None,
                 base_rotation=None, base_translation=None,
                 robot_gripper=(1.0, 0.0),
                 gripper_tolerance=0.0):
        if not isinstance(semantics, dict):
            raise ValueError("this deployment declares no semantics; tool poses cannot be converted without them")  # noqa: TRY004
        self.state_segments = self._segments(semantics, "state", state_dim)
        self.action_segments = self._segments(semantics, "action", action_shape[1])
        groups = {s.get("group", "single") for s in (*self.state_segments, *self.action_segments)
                  if s["kind"] in ("tool_position", "tool_rotation")}
        if group is None and len(groups) != 1:
            raise ValueError(f"this checkpoint declares tool poses for {sorted(groups)}; choose one with group=")
        self.group = group or next(iter(groups))
        tools = set()
        for label, segments in (("state", self.state_segments), ("action", self.action_segments)):
            driven = [s for s in segments if self._driven(s)]
            kinds = sorted(s["kind"] for s in driven if s["kind"] != "gripper")
            if kinds != ["tool_position", "tool_rotation"] or sum(s["kind"] == "gripper" for s in driven) > 1:
                raise ValueError(f"{label} needs one tool_position, one tool_rotation and at most one gripper "
                                 f"for {self.group!r}; it declares {[s['kind'] for s in driven]}")
            for segment in driven:
                if label == "action" and segment.get("reference") != "absolute":
                    raise ValueError(f"action segment {segment['name']!r} is not absolute")
                if segment["kind"] == "tool_rotation" and ROTATION_WIDTHS.get(segment.get("encoding")) != segment["width"]:
                    raise ValueError(f"segment {segment['name']!r} has encoding {segment.get('encoding')!r}, "
                                     f"which is not {segment['width']} values wide")
                if segment["kind"] == "gripper":
                    if segment.get("open_value") == segment.get("closed_value"):
                        raise ValueError(f"gripper segment {segment['name']!r} needs distinct open and closed values")
                    tk = segment.get("target_kind", "command")
                    if tk not in ("command", "stalled_aperture"):
                        raise ValueError(f"gripper segment {segment['name']!r} has unknown target_kind {tk!r}")
                    cr = segment.get("committed_range")
                    if cr is not None and (
                        not isinstance(cr, (list, tuple)) or len(cr) != 2 or float(cr[0]) >= float(cr[1])
                    ):
                        raise ValueError(f"gripper segment {segment['name']!r} has invalid committed_range {cr!r}")
            tools |= {s["tool"] for s in driven if s["kind"] != "gripper"}
        if len(tools) != 1 or next(iter(tools)) not in semantics.get("tools", {}):
            raise ValueError(f"state and actions must be poses of one declared tool frame; they name {sorted(tools)}")
        self.tool = next(iter(tools))
        self.tool_frame = semantics["tools"][self.tool]
        self.workspace_bounds = dict(workspace_bounds) if workspace_bounds is not None else None
        rate = semantics.get("control_rate_hz")
        if not isinstance(rate, (int, float)) or isinstance(rate, bool) or rate <= 0:
            raise ValueError("the declaration needs the control_rate_hz its rows were trained at")
        #: Declared facts the rollout loop follows: the rate one row was trained at, and the extra inputs.
        self.control_rate_hz = float(rate)
        self.kinematics = tool_kinematics(self.tool_frame, descriptions=descriptions, joint_names=joint_names,
                                          max_joint_step_rad=max_joint_step_rad,
                                          first_row_max_step_rad=first_row_max_step_rad,
                                          joint_limit_margin_rad=joint_limit_margin_rad, accept_norm=accept_norm,
                                          sub_stop_accept_norm=sub_stop_accept_norm,
                                          position_tolerance=position_tolerance,
                                          rotation_tolerance=rotation_tolerance,
                                          step_regularization=step_regularization,
                                          rotation_smooth_passes=rotation_smooth_passes,
                                          pose_smooth_passes=pose_smooth_passes,
                                          joint_smooth_passes=joint_smooth_passes,
                                          grasp_close_dwell_s=grasp_close_dwell_s,
                                          grasp_close_z_ceiling=grasp_close_z_ceiling,
                                          control_hz=self.control_rate_hz,
                                          joint_bounds=joint_bounds,
                                          base_rotation=base_rotation,
                                          base_translation=base_translation)
        d0 = self.kinematics._mj.MjData(self.kinematics.model)
        _, home_rot = self.kinematics._pose(d0, np.zeros(len(joint_names)))
        self._forward_z_sign = -1.0 if float(home_rot[0, 2]) < 0.0 else 1.0
        camera_fit = semantics.get("camera_fit", "stretch")
        if camera_fit not in ("stretch", "pad"):
            raise ValueError(f"camera_fit must be 'stretch' or 'pad', got {camera_fit!r}")
        self.camera_fit = str(camera_fit)
        action_grip = next((s for s in self.action_segments if self._driven(s) and s["kind"] == "gripper"), None)
        self.gripper_target_kind = str(action_grip.get("target_kind", "command")) if action_grip else "command"
        self.episode_time = semantics.get("episode_time") is True
        self.frame_stream = semantics.get("frame_stream") is True
        self.robot_gripper = tuple(float(v) for v in robot_gripper)
        self.gripper_tolerance = float(gripper_tolerance)
        self.horizon = int(action_shape[0])

    @staticmethod
    def _segments(semantics, label, width):
        segments = semantics.get(label)
        if not isinstance(segments, list) or sum(s.get("width", 0) for s in segments) != width:
            raise ValueError(f"{label} segments must cover exactly {width} values")
        for segment in segments:
            if segment.get("kind") not in ("tool_position", "tool_rotation", "gripper", "unused", "joint_position"):
                raise ValueError(f"{label} segment {segment.get('name')!r} has kind {segment.get('kind')!r}, "
                                 "which this rig cannot convert")
        return segments

    def _driven(self, segment):
        return segment.get("group", "single") == self.group and segment["kind"] != "unused"

    def _to_model_gripper(self, aperture, segment):
        (robot_open, robot_closed), model = self.robot_gripper, (segment["open_value"], segment["closed_value"])
        openness = (np.asarray(aperture, np.float64) - robot_closed) / (robot_open - robot_closed)
        return model[1] + openness * (model[0] - model[1])

    def _to_robot_aperture(self, values, segment):
        low, high = sorted((segment["open_value"], segment["closed_value"]))
        if values.min() < low - self.gripper_tolerance or values.max() > high + self.gripper_tolerance:
            raise ValueError(f"gripper values range from {values.min():.4f} to {values.max():.4f}, outside the "
                             f"declared [{low:g}, {high:g}] by more than {self.gripper_tolerance:g}")
        openness = (np.clip(values, low, high) - segment["closed_value"]) / (segment["open_value"] - segment["closed_value"])
        robot_open, robot_closed = self.robot_gripper
        return robot_closed + openness * (robot_open - robot_closed)

    def _rows(self, segments, positions, rotations, apertures, *, clamp_committed=False):
        """Rows of ``segments`` from tool positions, rotations and robot gripper apertures."""
        columns = []
        for segment in segments:
            if not self._driven(segment):
                undriven = segment.get("undriven_value")
                if undriven is None and segment["kind"] != "unused":
                    raise ValueError(f"segment {segment['name']!r} is another limb's and declares no undriven_value")
                fill = [0.0] * segment["width"] if undriven is None else undriven
                columns.append(np.tile(np.asarray(fill, np.float64), (len(positions), 1)))
            elif segment["kind"] == "tool_position":
                columns.append(positions)
            elif segment["kind"] == "tool_rotation":
                columns.append(encode_rotations(rotations, segment["encoding"]))
            else:
                grip_col = self._to_model_gripper(apertures, segment)
                cr = segment.get("committed_range")
                if clamp_committed and cr is not None:
                    grip_col = np.clip(grip_col, float(cr[0]), float(cr[1]))
                columns.append(grip_col.reshape(-1, 1))
        return np.concatenate(columns, axis=1).astype(np.float32)

    def _poses(self, joint_states):
        """Tool positions and rotations of joint states ``(N, 7)``, from this rig's kinematics."""
        poses_batch = getattr(self.kinematics, "_poses_batch", None)
        if callable(poses_batch):
            pos, rots, _ = poses_batch(joint_states)
            return pos, rots
        rows = self.kinematics.committed(joint_states, matrix_policy=False)  # position, rotation rows 0-1, gripper
        return rows[:, :3].astype(np.float64), decode_rotations(rows[:, 3:9], "matrix_rows")

    # rollout_loop passes ``matrix_policy`` to every pose converter; a declaration needs no such flag.
    def state(self, joint_state, *, matrix_policy=False):
        """The model's state for this rig's measured ``[joint1..6, gripper]``."""
        joint_state = np.asarray(joint_state, dtype=np.float64)
        positions, rotations = self._poses(joint_state[None])
        return self._rows(self.state_segments, positions, rotations, joint_state[None, 6])[0]

    def _to_canonical(self, rows, default_aperture):
        canonical = np.empty((len(rows), 10))
        canonical[:, 9] = default_aperture
        column = 0
        for segment in self.action_segments:
            values = rows[:, column:column + segment["width"]]
            column += segment["width"]
            if not self._driven(segment):
                continue
            if segment["kind"] == "tool_position":
                canonical[:, :3] = values
            elif segment["kind"] == "tool_rotation":
                canonical[:, 3:9] = decode_rotations(values, segment["encoding"])[:, :2].reshape(-1, 6)
            else:
                canonical[:, 9] = self._to_robot_aperture(values[:, 0], segment)
        return canonical

    def actions(self, rows, joint_state, *, matrix_policy=False, from_measured=True, anchor_pose=None):
        """Joint targets and gripper ``(<= K, 7)`` for the model's rows, solved from ``joint_state``.

        The chunk ends before the first pose out of reach or of the joint step bound; a first row out of
        reach raises ``UnreachableToolPose``. Without a declared gripper the measured aperture is kept.
        """
        rows = np.asarray(rows, dtype=np.float64)
        joint_state = np.asarray(joint_state, dtype=np.float64)
        width = sum(segment["width"] for segment in self.action_segments)
        if rows.ndim != 2 or rows.shape[1] != width or not np.isfinite(rows).all():
            raise ValueError(f"actions must be finite rows of {width} values")
        default_aperture = float(np.clip(joint_state[6], 0, 1))
        canonical = self._to_canonical(rows, default_aperture)
        canonical_anchor = None
        if anchor_pose is not None:
            anchor_arr = np.asarray(anchor_pose, dtype=np.float64).reshape(1, width)
            if np.isfinite(anchor_arr).all():
                canonical_anchor = self._to_canonical(anchor_arr, default_aperture)[0]
        canonical = self.kinematics.smooth_pose_chunk(canonical, anchor_pose=canonical_anchor)
        if self.workspace_bounds is not None:
            canonical = guard_forward_workspace(canonical, self.workspace_bounds, forward_sign=self._forward_z_sign)
        return self.kinematics.actions(canonical, joint_state, matrix_policy=False, from_measured=from_measured)

    def smooth_trajectory(self, solved, *, anchor=None):
        """Zero-phase joint-space filter delegated to ``self.kinematics`` (gripper untouched)."""
        return self.kinematics.smooth_trajectory(solved, anchor=anchor)

    def committed(self, joint_targets, *, matrix_policy=False):
        """Queued joint commands ``(k, 7)`` as the model's own rows: their tool poses and grippers."""
        joint_targets = np.asarray(joint_targets, dtype=np.float64)
        positions, rotations = self._poses(joint_targets)
        return self._rows(self.action_segments, positions, rotations, joint_targets[:, 6], clamp_committed=True)
