"""Robot-side conversion between tool poses and joint targets."""
import math
from pathlib import Path
import threading

import numpy as np


class UnreachableToolPose(ValueError):
    pass


class ToolPoseActions:
    """Use a configured MuJoCo robot model and keep commands within its joint limits."""

    # Residuals are scaled by these tolerances. A start pose inside one tolerance is kept as is; a solved
    # pose is accepted within ``accept_norm`` tolerances (or ``sub_stop_accept_norm`` for position when resting
    # on the joint 2 home stop).
    position_tolerance = 0.002
    rotation_tolerance = 0.02
    accept_norm = 1
    sub_stop_accept_norm = None
    # Row 0 may start farther from the measured joints than one row's step; None keeps the per-row bound.
    first_row_max_step_rad = None
    # Overhead base-wrist gimbal-lock regularization (in physical meters/rad so tighter solver tolerances keep
    # the same physical stiffness): when hinge 0 (base yaw) and hinge 4 (wrist yaw) align (|cos| above
    # ``gimbal_cos_threshold``) and their rotation-cancelling spin d = (e_0 - sign(cos)*e_4)/sqrt(2) moves the
    # tool by under ``gimbal_lever_threshold`` m/rad, damp joint 0 toward 0 (and resist downward wrist-pitch
    # droop on joint 3 while joint 1 rests on its lower stop). If the damped solve exceeds ``accept_norm``,
    # ``_solve`` falls back to the unregularized solve so every reachable pose remains reachable.
    gimbal_cos_threshold = 0.94
    gimbal_lever_threshold = 0.068
    gimbal_stiffness_m = 1.9
    gimbal_pitch_floor = -0.06
    # Optional per-step joint-displacement damping ||q - start|| inside ``_damped_solve`` (falls back to the
    # unregularized solve when needed so reachability never shrinks), and zero-phase [0.25, 0.50, 0.25] binomial
    # smoothing passes for noisy unpatchified action chunks.
    step_regularization = 0.0
    rotation_smooth_passes = 0
    pose_smooth_passes = 0
    joint_smooth_passes = 0
    grasp_close_dwell_s = 0.0
    grasp_close_dwell_rows = None
    grasp_close_z_ceiling = 0.035

    def __init__(self, *, model_path, base_body, tool_body, joint_names, max_joint_step_rad, control_hz=15.0):
        import mujoco
        from scipy.optimize import least_squares

        self._mj = mujoco
        self._least_squares = least_squares
        self.control_hz = float(control_hz)
        spec = mujoco.MjSpec.from_file(str(Path(model_path).expanduser()))
        # Preserve fixed tool and base links in URDFs.
        spec.compiler.fusestatic = False
        self.model = spec.compile()
        self.base = self.model.body(base_body).id
        self.tool = self.model.body(tool_body).id
        if self.base == self.tool or len(joint_names) != 6 or len(set(joint_names)) != 6:
            raise ValueError("Tool pose conversion needs distinct base/tool bodies and six ordered joints")
        joints = np.array([self.model.joint(name).id for name in joint_names])
        if not all(self.model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE) or not all(self.model.jnt_limited[joints]):
            raise ValueError("Tool pose conversion requires six limited hinge joints")
        self.qpos = self.model.jnt_qposadr[joints]
        self.dof = self.model.jnt_dofadr[joints]
        self.lower, self.upper = self.model.jnt_range[joints].T
        if not np.isfinite(max_joint_step_rad) or not 0 < max_joint_step_rad < np.pi:
            raise ValueError("max_joint_step_rad must be between zero and pi")
        self.max_step = max_joint_step_rad
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))
        self._quat = np.empty(4)
        self._vec = np.empty(3)
        self._tls = threading.local()
        grasp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "grasp_site")
        tip_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tip_left")
        tip_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tip_right")
        grip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        if grasp_id >= 0:
            if grasp_id == self.tool:
                self._fingertip_offset_in_tool = np.zeros(3, dtype=np.float64)
            else:
                d0 = mujoco.MjData(self.model)
                mujoco.mj_kinematics(self.model, d0)
                r_tool = d0.xmat[self.tool].reshape(3, 3)
                self._fingertip_offset_in_tool = r_tool.T @ (d0.xpos[grasp_id] - d0.xpos[self.tool])
        elif tip_l >= 0 and tip_r >= 0 and grip_id >= 0:
            d0 = mujoco.MjData(self.model)
            mujoco.mj_kinematics(self.model, d0)
            tip_vec = 0.5 * (d0.xpos[tip_l] + d0.xpos[tip_r]) - d0.xpos[grip_id]
            norm = float(np.linalg.norm(tip_vec))
            if norm > 1e-6:
                p_tip = d0.xpos[grip_id] + (0.1347 / norm) * tip_vec
                r_tool = d0.xmat[self.tool].reshape(3, 3)
                self._fingertip_offset_in_tool = r_tool.T @ (p_tip - d0.xpos[self.tool])
            else:
                self._fingertip_offset_in_tool = np.zeros(3, dtype=np.float64)
        elif tool_body == "gripper":
            self._fingertip_offset_in_tool = np.array([0.0, 0.0, 0.1347], dtype=np.float64)
        else:
            self._fingertip_offset_in_tool = np.zeros(3, dtype=np.float64)

    def _pose(self, data, joints):
        data.qpos[self.qpos] = joints
        self._mj.mj_kinematics(self.model, data)
        base_rotation = data.xmat[self.base].reshape(3, 3)
        offset = data.xpos[self.tool] - data.xpos[self.base]
        return base_rotation.T @ offset, base_rotation.T @ data.xmat[self.tool].reshape(3, 3)

    def _rotvec(self, rotation):
        quat, vector = self._quat, self._vec
        self._mj.mju_mat2Quat(quat, rotation.ravel())
        if quat[0] < 0:
            quat *= -1
        self._mj.mju_quat2Vel(vector, quat, 1.0)
        return vector.copy()

    def _checked_state(self, state):
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (7,) or not np.isfinite(state).all() or not 0 <= state[6] <= 1:
            raise ValueError("Robot state must have six finite joint angles and a normalized gripper")
        return state

    def _scratch_data(self):
        tls = getattr(self, "_tls", None)
        if tls is None:
            self._tls = tls = threading.local()
        data = getattr(tls, "data", None)
        if data is None:
            data = self._mj.MjData(self.model)
            tls.data = data
        return data

    def state(self, joint_state, *, matrix_policy=False):
        state = self._checked_state(joint_state)
        position, rotation = self._pose(self._scratch_data(), state[:6])
        if matrix_policy:
            quaternion = np.empty(4)
            self._mj.mju_mat2Quat(quaternion, rotation.ravel())
            return np.r_[position, quaternion, 1.0 - state[6]].astype(np.float32)
        return np.concatenate((position, self._rotvec(rotation), state[6:])).astype(np.float32)

    def committed(self, joint_targets, *, matrix_policy=True):
        """Encode the exact queued joint commands as absolute pose rows in the worker's own layout.

        Praxis rows are position, rotation matrix and an inverted gripper (width 13). With
        ``matrix_policy=False`` they are the rows ``actions`` reads: position, the first two rotation-matrix
        rows and the gripper (width 10).
        """
        data = self._scratch_data()
        rows = []
        for target in joint_targets:
            target = self._checked_state(target)
            position, rotation = self._pose(data, target[:6])
            if matrix_policy:
                rows.append(np.r_[position, rotation.ravel(), 1.0 - target[6]])
            else:
                rows.append(np.r_[position, rotation[:2].ravel(), target[6]])
        return np.asarray(rows, dtype=np.float32)

    def _frame_rotation(self):
        """Rotation from the base frame to the policy frame; None when they coincide."""
        return None

    def _jacobian(self, data, joints, kinematics_current=False):
        """Position and angular Jacobians of the tool in the policy frame (3 x 6 each).

        ``kinematics_current`` says ``data`` already holds the forward kinematics of ``joints``.
        """
        mj = self._mj
        if not kinematics_current:
            data.qpos[self.qpos] = joints
            mj.mj_kinematics(self.model, data)
        mj.mj_comPos(self.model, data)
        jacp, jacr = self._jacp, self._jacr
        mj.mj_jacBody(self.model, data, jacp, jacr, self.tool)
        base = data.xmat[self.base].reshape(3, 3).T
        position, angular = base @ jacp[:, self.dof], base @ jacr[:, self.dof]
        frame = self._frame_rotation()
        return (position, angular) if frame is None else (frame @ position, frame @ angular)

    def _gimbal_weights(self, position, angular, joints):
        """(w0, w3) residual weights when hinge 0 and hinge 4 are nearly coaxial; (0.0, 0.0) otherwise."""
        if self.gimbal_stiffness_m <= 0:
            return 0.0, 0.0
        cos_04 = float(angular[:, 0] @ angular[:, 4])
        abs_cos = abs(cos_04)
        if abs_cos <= self.gimbal_cos_threshold:
            return 0.0, 0.0
        inv_sqrt2 = 0.7071067811865475
        sign = -1.0 if cos_04 > 0.0 else 1.0
        d_pos = (position[:, 0] + sign * position[:, 4]) * inv_sqrt2
        d_rot = (angular[:, 0] + sign * angular[:, 4]) * inv_sqrt2
        lever = math.hypot(float(np.linalg.norm(d_pos)), 0.1 * float(np.linalg.norm(d_rot)))
        if lever >= self.gimbal_lever_threshold:
            return 0.0, 0.0
        alpha_cos = min(1.0, (abs_cos - self.gimbal_cos_threshold) / max(0.985 - self.gimbal_cos_threshold, 1e-6))
        alpha_lever = 1.0 - lever / self.gimbal_lever_threshold
        w0 = (self.gimbal_stiffness_m / self.position_tolerance) * alpha_cos * alpha_lever
        w3 = 0.35 * w0 if joints[1] <= self.lower[1] + 0.015 else 0.0
        return float(w0), float(w3)

    def _damped_solve(self, data, target_position, target_rotation, start, lower, upper, start_error=None,
                      *, first_jacobian=None, gimbal_weights=(0.0, 0.0), step_weight=0.0):
        """Levenberg-Marquardt with an analytic Jacobian, inside the joint box; None when it does not converge.

        Same residual and acceptance as the ``least_squares`` fallback in ``_solve``, which handles every
        case this does not reach, so a target is reachable exactly when it was before.
        """
        position_tolerance, rotation_tolerance = self.position_tolerance, self.rotation_tolerance
        inv_pos = 1.0 / position_tolerance
        inv_rot = 1.0 / rotation_tolerance
        rot_accept = self.accept_norm * self.accept_norm
        sub_norm = self.accept_norm if self.sub_stop_accept_norm is None else self.sub_stop_accept_norm
        sub_accept = sub_norm * sub_norm
        jacobian = np.empty((6, 6), dtype=np.float64)
        w0, w3 = gimbal_weights
        ws2 = float(step_weight * step_weight) if step_weight > 0 else 0.0
        q0_ref = float(np.clip(0.0, lower[0], upper[0])) if w0 > 0 else 0.0
        q3_ref = float(np.clip(self.gimbal_pitch_floor, lower[3], upper[3])) if w3 > 0 else 0.0

        def residual(joints):
            position, rotation = self._pose(data, joints)
            err = np.empty(6, dtype=np.float64)
            err[:3] = (target_position - position) * inv_pos
            err[3:] = self._rotvec(target_rotation @ rotation.T) * inv_rot
            return err

        def objective(err, q):
            val = float(err @ err)
            if ws2 > 0:
                dq = q - start
                val += ws2 * float(dq @ dq)
            if w0 > 0:
                r0 = w0 * (q[0] - q0_ref)
                val += r0 * r0
                if w3 > 0 and q[3] < q3_ref:
                    r3 = w3 * (q[3] - q3_ref)
                    val += r3 * r3
            return val

        def converged(error, pos_limit, rot_limit):
            return error[:3] @ error[:3] <= pos_limit and error[3:] @ error[3:] <= rot_limit

        joints = start
        error = residual(joints) if start_error is None else start_error
        cost = objective(error, joints)
        kinematics_current = True  # residual(start) was the last pose evaluated, here or in ``_solve``
        damping = 1e-2
        for iter_idx in range(25):
            if w0 <= 0 and ws2 <= 0 and converged(error, 0.01, 0.01):
                break
            if iter_idx == 0 and first_jacobian is not None:
                position, angular = first_jacobian
            else:
                position, angular = self._jacobian(data, joints, kinematics_current)
            jacobian[:3] = (-inv_pos) * position
            jacobian[3:] = (-inv_rot) * angular
            gradient = jacobian.T @ error
            if ws2 > 0:
                gradient = gradient + ws2 * (joints - start)
            sub_stop_droop = w3 > 0 and joints[3] < q3_ref
            if w0 > 0:
                gradient[0] += w0 * w0 * (joints[0] - q0_ref)
                if sub_stop_droop:
                    gradient[3] += w3 * w3 * (joints[3] - q3_ref)
            free = ~(((joints <= lower + 1e-9) & (gradient > 0)) | ((joints >= upper - 1e-9) & (gradient < 0)))
            if not np.any(free) or np.max(np.abs(gradient[free])) < 1e-3:
                break
            sub_j, sub_g = jacobian[:, free], gradient[free]
            normal = sub_j.T @ sub_j
            if ws2 > 0:
                normal.flat[::len(sub_g) + 1] += ws2
            if w0 > 0:
                free_idx = np.flatnonzero(free)
                if free[0]:
                    normal[0, 0] += w0 * w0
                if sub_stop_droop and free[3]:
                    loc = int(np.searchsorted(free_idx, 3))
                    normal[loc, loc] += w3 * w3
            diagonal = np.diag(normal) + 1e-9
            for _ in range(8):
                lhs = normal.copy()
                lhs.flat[::len(sub_g) + 1] += damping * diagonal
                step = np.zeros_like(joints)
                step[free] = -np.linalg.solve(lhs, sub_g)
                trial = np.clip(joints + step, lower, upper)
                trial_error = residual(trial)
                trial_cost = objective(trial_error, trial)
                if trial_cost < cost:
                    step_inf = float(np.max(np.abs(trial - joints)))
                    joints, error, cost = trial, trial_error, trial_cost
                    kinematics_current = True  # the accepted trial was the last pose evaluated
                    damping = max(damping * 0.3, 1e-9)
                    on_stop = joints[1] <= self.lower[1] + 0.05
                    if step_inf < 1e-4 and converged(error, sub_accept if on_stop else rot_accept, rot_accept):
                        return joints
                    break
                damping *= 10
                kinematics_current = False
            else:
                break
        on_home_stop = joints[1] <= self.lower[1] + 0.05
        pos_accept = sub_accept if on_home_stop else rot_accept
        return joints if converged(error, pos_accept, rot_accept) else None

    def _solve(self, data, target_position, target_rotation, previous, max_step=None):
        max_step = self.max_step if max_step is None else max_step
        lower = np.maximum(self.lower, previous - max_step)
        upper = np.minimum(self.upper, previous + max_step)
        if np.any(lower >= upper):
            raise UnreachableToolPose("No joint target lies within both the joint limits and step bound")

        position_tolerance, rotation_tolerance = self.position_tolerance, self.rotation_tolerance

        def residual(joints):
            position, rotation = self._pose(data, joints)
            return np.concatenate((
                (target_position - position) / position_tolerance,
                self._rotvec(target_rotation @ rotation.T) / rotation_tolerance,
            ))

        joints = np.clip(previous, lower, upper)
        error = residual(joints)
        if error[:3] @ error[:3] <= 1 and error[3:] @ error[3:] <= 1:
            return joints
        first_jac = self._jacobian(data, joints, True)
        w0, w3 = self._gimbal_weights(first_jac[0], first_jac[1], joints)
        ws = float(self.step_regularization)
        if w0 > 0 or ws > 0:
            damped = self._damped_solve(data, target_position, target_rotation, joints, lower, upper, error,
                                        first_jacobian=first_jac, gimbal_weights=(w0, w3), step_weight=ws)
            if damped is not None:
                return damped
            error = residual(joints)
            if w0 > 0 and ws > 0:
                gimbal_only = self._damped_solve(data, target_position, target_rotation, joints, lower, upper, error,
                                                 first_jacobian=first_jac, gimbal_weights=(w0, w3))
                if gimbal_only is not None:
                    return gimbal_only
                error = residual(joints)
        fast = self._damped_solve(data, target_position, target_rotation, joints, lower, upper, error,
                                  first_jacobian=first_jac)
        if fast is not None:
            return fast
        scale = np.r_[np.full(3, 1 / position_tolerance), np.full(3, 1 / rotation_tolerance)]

        def jacobian(q):  # analytic, instead of 6 finite-difference residuals per iteration
            return -np.vstack(self._jacobian(data, q)) * scale[:, None]

        result = self._least_squares(residual, joints, jac=jacobian, bounds=(lower, upper), max_nfev=40)
        on_home_stop = result.x[1] <= self.lower[1] + 0.05
        pos_norm = (self.sub_stop_accept_norm if (on_home_stop and self.sub_stop_accept_norm is not None)
                    else self.accept_norm)
        if np.linalg.norm(result.fun[:3]) <= pos_norm and np.linalg.norm(result.fun[3:]) <= self.accept_norm:
            return result.x
        raise UnreachableToolPose("Tool target is unreachable within the configured joint limits and step bound")

    @staticmethod
    def _orthonormalize_rows(flat9):
        r0 = flat9[:, 0:3].copy()
        norms0 = np.linalg.norm(r0, axis=1, keepdims=True)
        if np.any(norms0 < 1e-6):
            return None
        r0 /= norms0
        r1 = flat9[:, 3:6].copy()
        r1 -= r0 * np.sum(r0 * r1, axis=1, keepdims=True)
        norms1 = np.linalg.norm(r1, axis=1, keepdims=True)
        if np.any(norms1 < 1e-6):
            return None
        r1 /= norms1
        return np.stack((r0, r1, np.cross(r0, r1)), axis=1)

    def _decode_pose_rows(self, arr):
        """Decode single-arm pose rows of width 13 (matrix), 10 (rot6d), or 8 (xyzw quat) into (pos, mats, g_open)."""
        width = arr.shape[1]
        if width == 13:
            matrices = arr[:, 3:12].reshape(-1, 3, 3)
            bad = (np.linalg.det(matrices) <= 0) | (
                np.abs(matrices @ matrices.transpose(0, 2, 1) - np.eye(3)).max((1, 2)) > 0.05
            )
            if bad.any():
                return None
            mats = self._orthonormalize_rows(arr[:, 3:12])
            return None if mats is None else (arr[:, :3].copy(), mats, 1.0 - arr[:, 12])
        if width == 10:
            r0 = arr[:, 3:6].copy()
            norms0 = np.linalg.norm(r0, axis=1, keepdims=True)
            if np.any(norms0 < 1e-6):
                return None
            r0 /= norms0
            r1 = arr[:, 6:9].copy()
            r1 -= r0 * np.sum(r0 * r1, axis=1, keepdims=True)
            norms1 = np.linalg.norm(r1, axis=1, keepdims=True)
            if np.any(norms1 < 1e-6):
                return None
            r1 /= norms1
            mats = np.stack((r0, r1, np.cross(r0, r1)), axis=1)
            return arr[:, :3].copy(), mats, arr[:, 9].copy()
        if width == 8:
            norms = np.linalg.norm(arr[:, 3:7], axis=1)
            if np.any(np.abs(norms - 1.0) > 0.1):
                return None
            mats = np.empty((len(arr), 3, 3), dtype=np.float64)
            buf = np.empty(9, dtype=np.float64)
            for i, row in enumerate(arr):
                self._mj.mju_quat2Mat(buf, np.r_[row[6], row[3:6]] / norms[i])
                mats[i] = buf.reshape(3, 3)
            return arr[:, :3].copy(), mats, arr[:, 7].copy()
        return None

    def _encode_pose_rows(self, template_arr, pos, mats, g_open):
        width = template_arr.shape[1]
        out = template_arr.copy()
        out[:, :3] = pos
        if width == 13:
            out[:, 3:12] = mats.reshape(len(out), 9)
            out[:, 12] = 1.0 - g_open
        elif width == 10:
            out[:, 3:9] = mats[:, :2, :].reshape(len(out), 6)
            out[:, 9] = g_open
        elif width == 8:
            wxyz = np.empty(4, dtype=np.float64)
            for i in range(len(out)):
                self._mj.mju_mat2Quat(wxyz, mats[i].ravel())
                xyzw = np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float64)
                if float(xyzw @ template_arr[i, 3:7]) < 0.0:
                    xyzw = -xyzw
                out[i, 3:7] = xyzw
            out[:, 7] = g_open
        return out

    def _effective_dwell_rows(self):
        if self.grasp_close_dwell_rows is not None:
            return int(self.grasp_close_dwell_rows)
        return int(round(float(self.grasp_close_dwell_s) * float(self.control_hz)))

    def smooth_pose_chunk(self, rows, *, anchor_pose=None):
        """Representation-agnostic SE(3) Nyquist filter + physical fingertip belt-trough close dwell
        shared across all Cartesian tool-pose policies (13-col matrix, 10-col rot6d, 8-col quaternion)."""
        passes = int(self.pose_smooth_passes)
        dwell = self._effective_dwell_rows()
        arr = np.asarray(rows, dtype=np.float64)
        if (passes <= 0 and dwell <= 0) or arr.ndim != 2 or len(arr) < 2 or not np.isfinite(arr).all():
            return rows
        decoded = self._decode_pose_rows(arr)
        if decoded is None:
            return rows
        pos, mats, g_open = decoded
        if passes > 0:
            anchor_pos = anchor_rot = None
            if anchor_pose is not None:
                anchor_arr = np.asarray(anchor_pose, dtype=np.float64).reshape(1, arr.shape[1])
                anchor_dec = self._decode_pose_rows(anchor_arr)
                if anchor_dec is not None:
                    anchor_pos, anchor_rot = anchor_dec[0][0], anchor_dec[1][0]
            for p in range(passes):
                p_left = anchor_pos if (p == 0 and anchor_pos is not None) else (2.0 * pos[0] - pos[1])
                p_pad = np.vstack((p_left[None], pos, pos[-1:]))
                pos = 0.25 * p_pad[:-2] + 0.50 * p_pad[1:-1] + 0.25 * p_pad[2:]
                r_left = anchor_rot[None] if (p == 0 and anchor_rot is not None) else mats[:1]
                r_pad = np.concatenate((r_left, mats, mats[-1:]), axis=0)
                blended = self._orthonormalize_rows(
                    (0.25 * r_pad[:-2] + 0.50 * r_pad[1:-1] + 0.25 * r_pad[2:]).reshape(len(arr), 9)
                )
                if blended is None:
                    break
                mats = blended
        if dwell > 0 and g_open[0] > 0.35:
            frame = self._frame_rotation()
            v_up = np.array([0.0, 0.0, 1.0]) if frame is None else (frame @ np.array([0.0, 0.0, 1.0]))
            p_tip = pos + np.einsum("nij,j->ni", mats, self._fingertip_offset_in_tool)
            z_tip = p_tip @ v_up
            closed_idx = np.where((g_open < 0.48) & (z_tip < self.grasp_close_z_ceiling))[0]
            if len(closed_idx) and float(np.min(g_open[int(closed_idx[0]):])) < 0.32:
                c0 = int(closed_idx[0])
                end = min(len(arr), c0 + dwell + 1)
                z_trough = float(np.min(z_tip[max(0, c0 - max(2, dwell)):end]))
                dz = np.minimum(0.0, z_trough - z_tip[c0:end])
                pos = pos.copy()
                pos[c0:end] += dz[:, None] * v_up[None, :]
                g_open = g_open.copy()
                g_open[c0:end] = np.minimum(g_open[c0:end], 0.0)
        out = self._encode_pose_rows(arr, pos, mats, g_open)
        return out.astype(np.asarray(rows).dtype, copy=False)

    def smooth_trajectory(self, solved, *, anchor=None):
        """Zero-phase [0.25, 0.50, 0.25] joint-space filter within joint limits (gripper untouched)."""
        passes = int(self.joint_smooth_passes)
        arr = np.asarray(solved)
        if passes <= 0 or arr.ndim != 2 or len(arr) < 2 or arr.shape[1] < 6:
            return solved
        out = arr.copy()
        q = out[:, :6].astype(np.float64)
        anchor_q = None if anchor is None else np.asarray(anchor, dtype=np.float64)[:6]
        for p in range(passes):
            left = anchor_q if (p == 0 and anchor_q is not None) else (2.0 * q[0] - q[1])
            pad = np.vstack((left[None], q, q[-1:]))
            q = np.clip(0.25 * pad[:-2] + 0.50 * pad[1:-1] + 0.25 * pad[2:], self.lower, self.upper)
        out[:, :6] = q.astype(out.dtype)
        return out

    def _can_use_fast_c_ik(self):
        return (
            type(self)._pose in (ToolPoseActions._pose, QuatToolPoseActions._pose, HolesawBimanualActions._pose)
            and type(self)._frame_rotation in (ToolPoseActions._frame_rotation, QuatToolPoseActions._frame_rotation)
            and type(self)._solve is ToolPoseActions._solve
            and type(self)._damped_solve is ToolPoseActions._damped_solve
            and "_solve" not in self.__dict__
            and "_damped_solve" not in self.__dict__
        )

    def actions(self, rows, joint_state, *, matrix_policy=False, from_measured=True):
        rows = np.asarray(rows, dtype=np.float64)
        width = 13 if matrix_policy else 10
        if rows.ndim != 2 or not len(rows) or rows.shape[1] != width or not np.isfinite(rows).all():
            raise ValueError(f"Tool actions must be finite rows of width {width}")
        joints = self._checked_state(joint_state)[:6]
        data = self._scratch_data()
        if matrix_policy:
            matrices = rows[:, 3:12].reshape(-1, 3, 3)
            bad = (np.linalg.det(matrices) <= 0) | (np.abs(matrices @ matrices.transpose(0, 2, 1) - np.eye(3)).max((1, 2)) > 0.05)
            if bad.any():
                raise ValueError(f"Invalid rotation matrix in tool action row {int(np.argmax(bad))}")
            rot_passes = int(self.rotation_smooth_passes)
            if rot_passes > 0 and len(rows) >= 2 and np.all((rows[:, -1] >= 0) & (rows[:, -1] <= 1)):
                mats = self._orthonormalize_rows(rows[:, 3:12])
                if mats is not None:
                    for _ in range(rot_passes):
                        pad = np.concatenate((mats[:1], mats, mats[-1:]), axis=0)
                        blended = self._orthonormalize_rows((0.25 * pad[:-2] + 0.50 * pad[1:-1] + 0.25 * pad[2:]).reshape(len(rows), 9))
                        if blended is None:
                            break
                        mats = blended
                    rows = rows.copy()
                    rows[:, 3:12] = mats.reshape(len(rows), 9)

        grippers = 1.0 - rows[:, -1] if matrix_policy else rows[:, -1]
        first = rows[:, 3:6].copy()
        second = rows[:, 6:9].copy()
        norms0 = np.linalg.norm(first, axis=1)
        bad_first = (norms0 < 1e-6) | (grippers < 0.0) | (grippers > 1.0)
        if bad_first.any():
            raise ValueError(f"Invalid rotation or gripper in tool action row {int(np.argmax(bad_first))}")
        first /= norms0[:, None]
        second -= first * np.sum(first * second, axis=1, keepdims=True)
        norms1 = np.linalg.norm(second, axis=1)
        bad_second = norms1 < 1e-6
        if bad_second.any():
            raise ValueError(f"Degenerate rotation in tool action row {int(np.argmax(bad_second))}")
        second /= norms1[:, None]
        third = np.cross(first, second)
        target_mats = np.stack((first, second, third), axis=1)

        if self._can_use_fast_c_ik():
            from _fast_tool_ik import solve_pose_sequence_fast

            solved_q = solve_pose_sequence_fast(
                self, data, rows[:, :3], target_mats, joints, from_measured=from_measured
            )
            if solved_q is not None:
                n_kept = len(solved_q)
                output = np.empty((n_kept, 7), dtype=np.float32)
                output[:, :6] = solved_q
                output[:, 6] = grippers[:n_kept]
                return output

        output = np.empty((len(rows), 7), dtype=np.float32)
        for i in range(len(rows)):
            try:
                joints = self._solve(data, rows[i, :3], target_mats[i], joints,
                                     max_step=max(self.max_step, self.first_row_max_step_rad)
                                     if i == 0 and from_measured and self.first_row_max_step_rad else None)
            except UnreachableToolPose as error:
                if i:
                    return output[:i].copy()
                raise UnreachableToolPose(f"Tool action row {i}: {error}") from error
            output[i, :6], output[i, 6] = joints, grippers[i]
        return output


class QuatToolPoseActions(ToolPoseActions):
    """Rho's end-effector contract: rows ``[x y z qx qy qz qw gripper]``, absolute, gripper 1 = open.

    Use the ``rho_tool`` body of ``configs/yam_holesaw_kinematics.urdf``. Rho's tool frame is the
    flange FK composed with its fitted tool transform, so the URDF holds that transform and this class
    only converts quaternions. The Rho base frame is this URDF's ``base`` frame (the BusyBox calibration
    fit needed no base offset); ``base_rotation`` and ``base_translation`` give a fixed transform
    from the model base to the policy base for a rig where that stops being true.
    """

    # Solve tightly (0.2 mm, 0.002 rad) but accept a pose within 2 mm, 0.02 rad, the other adapters' tolerance.
    position_tolerance = 0.0002
    rotation_tolerance = 0.002
    accept_norm = 10
    # Row 0 is solved from the MEASURED joints, which lag the model's first command: in the 30 Hz Holesaw data the first
    # action row is more than 0.06 rad from the measured joints in 59% of frames (p99 0.40 rad), because actions are leader
    # commands. Row 0 is therefore bounded only by the joint limits and this generous cap; the executor's per-tick clamp
    # limits the actual motion. Later rows keep the per-row step bound (consecutive rows are one control tick apart).
    first_row_max_step_rad = 1.0

    def __init__(self, *, base_rotation=None, base_translation=None, **kwargs):
        super().__init__(**kwargs)
        self._base_rotation = np.eye(3) if base_rotation is None else np.asarray(base_rotation, dtype=np.float64)
        self._base_translation = np.zeros(3) if base_translation is None else np.asarray(base_translation, dtype=np.float64)
        if (self._base_rotation.shape != (3, 3) or self._base_translation.shape != (3,)
                or not np.allclose(self._base_rotation @ self._base_rotation.T, np.eye(3), atol=1e-6)
                or np.linalg.det(self._base_rotation) <= 0):
            raise ValueError("Base transform needs a proper 3x3 rotation and a 3-vector translation")

    def _frame_rotation(self):
        return self._base_rotation

    def _pose(self, data, joints):
        position, rotation = super()._pose(data, joints)
        return self._base_rotation @ position + self._base_translation, self._base_rotation @ rotation

    def state(self, joint_state, *, matrix_policy=False):
        state = self._checked_state(joint_state)
        position, rotation = self._pose(self._scratch_data(), state[:6])
        wxyz = np.empty(4)
        self._mj.mju_mat2Quat(wxyz, rotation.ravel())
        if wxyz[0] < 0:
            wxyz = -wxyz
        return np.r_[position, wxyz[1:], wxyz[0], state[6]].astype(np.float32)

    def committed(self, joint_targets, *, matrix_policy=False):
        """Rho rows for the exact queued joint commands: forward kinematics of each target in ``rho_tool``.

        These are what the arm will run, so the worker conditions on the executed plan rather than on its own
        earlier rows, which differ from it by the IK residual (under 2 mm and 0.02 rad, usually far less).
        """
        return np.stack([self.state(target) for target in joint_targets])

    def actions(self, rows, joint_state, *, matrix_policy=False, from_measured=True):
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim != 2 or not len(rows) or rows.shape[1] != 8 or not np.isfinite(rows).all():
            raise ValueError("Quaternion tool actions must be finite rows of width 8")
        joints = self._checked_state(joint_state)[:6]
        data = self._scratch_data()
        norms = np.linalg.norm(rows[:, 3:7], axis=1)
        bad_q = np.abs(norms - 1.0) > 0.1
        if bad_q.any():
            raise ValueError(f"Invalid quaternion in tool action row {int(np.argmax(bad_q))}")
        # Convert xyzw unit quaternions to 3x3 rotation matrices (matching mju_quat2Mat).
        q_unit = rows[:, 3:7] / norms[:, None]
        qx, qy, qz, qw = q_unit[:, 0], q_unit[:, 1], q_unit[:, 2], q_unit[:, 3]
        target_mats = np.empty((len(rows), 3, 3), dtype=np.float64)
        target_mats[:, 0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
        target_mats[:, 0, 1] = 2.0 * (qx * qy - qw * qz)
        target_mats[:, 0, 2] = 2.0 * (qx * qz + qw * qy)
        target_mats[:, 1, 0] = 2.0 * (qx * qy + qw * qz)
        target_mats[:, 1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
        target_mats[:, 1, 2] = 2.0 * (qy * qz - qw * qx)
        target_mats[:, 2, 0] = 2.0 * (qx * qz - qw * qy)
        target_mats[:, 2, 1] = 2.0 * (qy * qz + qw * qx)
        target_mats[:, 2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
        grippers = np.clip(rows[:, 7], 0.0, 1.0)

        if self._can_use_fast_c_ik():
            from _fast_tool_ik import solve_pose_sequence_fast

            solved_q = solve_pose_sequence_fast(
                self, data, rows[:, :3], target_mats, joints, from_measured=from_measured
            )
            if solved_q is not None:
                n_kept = len(solved_q)
                output = np.empty((n_kept, 7), dtype=np.float32)
                output[:, :6] = solved_q
                output[:, 6] = grippers[:n_kept]
                return output

        output = np.empty((len(rows), 7), dtype=np.float32)
        for i in range(len(rows)):
            try:
                joints = self._solve(data, rows[i, :3], target_mats[i], joints,
                                     max_step=max(self.max_step, self.first_row_max_step_rad)
                                     if i == 0 and from_measured else None)
            except UnreachableToolPose as error:
                if i:
                    return output[:i].copy()
                raise UnreachableToolPose(f"Tool action row {i}: {error}") from error
            output[i, :6], output[i, 6] = joints, grippers[i]
        return output


class ConveyorToolPoseMixin:
    """Shared physical conditioning for every Cartesian tool-pose conveyor policy (Praxis, Rho, Verne, ...).

    Every tool-pose model shares the same physical URDF kinematics, leader-command row-0 lag, home-stop
    compression, Nyquist checkerboard anti-aliasing, and 200 ms fingertip belt-trough close dwell — computed
    automatically from ``control_hz`` and the URDF's ``tool -> grasp_site`` offset regardless of whether the
    checkpoint encodes rotations as 3x3 matrices (Praxis), 6D rows (Verne), or quaternions (Rho).
    """

    first_row_max_step_rad = 1.0
    step_floor_rad = 0.16
    sub_stop_accept_norm = 20.0
    step_regularization = 3.5
    pose_smooth_passes = 1
    joint_smooth_passes = 1
    grasp_close_dwell_s = 0.20
    grasp_close_z_ceiling = 0.022

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_step = max(self.max_step, self.step_floor_rad)


class HolesawRhoActions(ConveyorToolPoseMixin, QuatToolPoseActions):
    """Holesaw 30 Hz Rho adapter: inherits shared conveyor tool-pose Nyquist filtering & 200 ms fingertip
    belt-trough dwell while keeping 0.5 mm interior precision and accepting ~8.5 deg off-manifold quaternions."""

    position_tolerance = 0.0005
    rotation_tolerance = 0.015
    accept_norm = 10.0
    sub_stop_accept_norm = 25.0


class HolesawVerneActions(ConveyorToolPoseMixin, ToolPoseActions):
    """Holesaw Verne adapter: inherits shared conveyor tool-pose Nyquist filtering, 200 ms fingertip dwell
    (mapped automatically from flange ``gripper`` to ``grasp_site``), and sub-stop home projection."""

    accept_norm = 2.0
    rotation_tolerance = 0.08


class HolesawSingleArmActions(ConveyorToolPoseMixin, ToolPoseActions):
    """The single-arm Holesaw Praxis checkpoint (hf://orchestrallabs/praxis-1-holesaw-single-arm): the working
    arm alone, its pose at ``grasp_site`` in its own base frame, as the dataset recorded it (no rig mount, no
    parked arm). Inherits shared ``ConveyorToolPoseMixin`` conditioning."""

    step_floor_rad = 0.2
    accept_norm = 2
    sub_stop_accept_norm = 20
    rotation_tolerance = 0.1
    step_regularization = 4.0
    rotation_smooth_passes = 1


class HolesawRecipeBimanualActions(HolesawSingleArmActions):
    """Bimanual Praxis-1 Holesaw checkpoints trained by ``orchestral/models/praxis1/finetune.py``:
    working arm in the left slot (``0..7`` / ``0..12``) in its own base frame at ``grasp_site``, and the dataset's
    constant base-frame parked right arm in the right slot (``8..15`` / ``13..25``)."""

    parked_state = np.array([-0.234083, 0.069007, 0.151377, -0.13859866,
                             0.73765181, -0.05479971, -0.65852654, 0.009264], dtype=np.float32)

    def state(self, joint_state, *, matrix_policy=True):
        return np.r_[super().state(joint_state, matrix_policy=True), self.parked_state]

    def committed(self, joint_targets, *, matrix_policy=True):
        working = super().committed(joint_targets, matrix_policy=True)
        matrix = np.empty(9)
        self._mj.mju_quat2Mat(matrix, self.parked_state[3:7].astype(np.float64))
        parked = np.r_[self.parked_state[:3], matrix, self.parked_state[-1]].astype(np.float32)
        return np.column_stack((working, np.broadcast_to(parked, (len(working), 13))))

    def smooth_pose_chunk(self, rows, *, anchor_pose=None):
        arr = np.asarray(rows)
        if arr.ndim != 2 or arr.shape[1] != 26 or len(arr) < 2:
            return rows
        left_anchor = None if anchor_pose is None else np.asarray(anchor_pose)[:13]
        out = arr.copy()
        out[:, :13] = super().smooth_pose_chunk(arr[:, :13], anchor_pose=left_anchor)
        return out

    def actions(self, rows, joint_state, *, matrix_policy=True, from_measured=True):
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != 26 or not np.isfinite(rows).all():
            raise ValueError("Bimanual Holesaw actions must have 26 finite values per row")
        return super().actions(rows[:, :13], joint_state, matrix_policy=True, from_measured=from_measured)


class HolesawBimanualActions(ToolPoseActions):
    """The Holesaw training rig puts the physical working arm in the right policy slot."""

    # Row 0 is solved from the MEASURED joints, which lag the model's first command (Holesaw actions are leader
    # commands), so it needs the same generous cap as QuatToolPoseActions; the executor's per-tick cap
    # (both_arm_max_delta) limits the actual motion. Later rows keep the per-row step bound.
    first_row_max_step_rad = 1.0
    # The arm starts a run near all-zero joints, a near-singular pose (smallest tool-Jacobian singular value 0.046,
    # against 0.125 mid-workspace): unfolding the wrist takes 0.2-0.27 rad in rows 2-4, past the 0.12 rad per-row bound,
    # so a cold-start chunk stopped after 1-4 rows (or 0) and was replanned. The executor follows up to 0.2 rad per
    # tick (both_arm_max_delta), so the plan may use that; at this pose the solver also lands 3-4 mm from a target,
    # past the default 2 mm acceptance. On 14 real Holesaw starts this solves all 24 rows (worst error 3.2 mm).
    step_floor_rad = 0.2
    accept_norm = 2
    working_mount = np.array([0.29985, -0.30516, 0.30165])
    parked_state = np.array([0.06576730, 0.37384747, 0.45302705, -0.13859866,
                             0.73765181, -0.05479971, -0.65852654, 0.009264], dtype=np.float32)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_step = max(self.max_step, self.step_floor_rad)

    def _pose(self, data, joints):
        position, rotation = super()._pose(data, joints)
        return self.working_mount + position, rotation

    def state(self, joint_state, *, matrix_policy=True):
        return np.r_[self.parked_state, super().state(joint_state, matrix_policy=True)]

    def committed(self, joint_targets, *, matrix_policy=True):
        working = super().committed(joint_targets)
        matrix = np.empty(9)
        self._mj.mju_quat2Mat(matrix, self.parked_state[3:7].astype(np.float64))
        parked = np.r_[self.parked_state[:3], matrix, self.parked_state[-1]].astype(np.float32)
        return np.column_stack((np.broadcast_to(parked, (len(working), 13)), working))

    def actions(self, rows, joint_state, *, matrix_policy=True, from_measured=True):
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != 26 or not np.isfinite(rows).all():
            raise ValueError("Bimanual Holesaw actions must have 26 finite values per row")
        return super().actions(rows[:, 13:], joint_state, matrix_policy=True, from_measured=from_measured)
