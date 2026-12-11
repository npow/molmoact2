"""Committed-action conditioning and physical belt-grasp conditioning for joint-space conveyor policies.

The Holesaw GR00T checkpoint normalizes the gripper within about [0, 0.96]. A Worker without the platform
clamp (PR #2661) rejects committed gripper rows outside it, and the YAM rollout commits 1.0 for a fully open
gripper. The Worker is conditioned on the clamped rows; the chunk handed back to the robot keeps the rows the
robot executes.
"""

from pathlib import Path
import threading

import numpy as np

GR00T_COMMITTED_GRIPPER_RANGE = (0.0, 0.95)


def gr00t_conditioning_prefix(prefix):
    """The committed rows to send: the gripper clamped into the checkpoint's range, the joints untouched."""
    conditioned = np.array(prefix, dtype=np.float32, copy=True)
    conditioned[:, 6] = np.clip(conditioned[:, 6], *GR00T_COMMITTED_GRIPPER_RANGE)
    return conditioned


def smooth_committed_joint_handoff(chunk, prefix_len, *, ramp_rows=4, min_seam_step_rad=0.08):
    """Ramp out stock ``replacement`` C0 joint jumps at ``chunk[prefix_len, :6]`` over ``ramp_rows`` ticks.

    Joint-space checkpoints without training-time per-token RTC (such as stock GR00T and MolmoAct2 fine-tunes)
    preserve ``chunk[:prefix_len]`` via ``replacement`` while leaving an unguided C0 step offset into an
    internally smooth suffix ``chunk[prefix_len:]`` (up to 0.35-0.50 rad in one 67 ms tick). Linearly decaying
    that boundary offset over ``ramp_rows`` ticks preserves ``chunk[:prefix_len]`` and ``chunk[:, 6]`` (the
    gripper) bit-for-bit and reaches the exact unmodified policy trajectory by ``prefix_len + ramp_rows``.
    """
    n_rows = len(chunk)
    if prefix_len <= 0 or prefix_len >= n_rows or ramp_rows <= 1 or chunk.shape[1] < 7:
        return chunk
    seam_step = float(np.max(np.abs(chunk[prefix_len, :6] - chunk[prefix_len - 1, :6])))
    if seam_step <= min_seam_step_rad:
        return chunk
    out = chunk.copy()
    anchor = out[prefix_len - 1, :6]
    prev_step = (out[prefix_len - 1, :6] - out[prefix_len - 2, :6]) if prefix_len >= 2 else np.zeros(6, dtype=out.dtype)
    expected = anchor + 0.5 * prev_step
    discontinuity = expected - out[prefix_len, :6]
    n_ramp = min(int(ramp_rows), n_rows - prefix_len)
    for i in range(n_ramp):
        decay = (n_ramp - i) / (n_ramp + 1)
        out[prefix_len + i, :6] = out[prefix_len + i, :6] + decay * discontinuity
    return out


class ConveyorJointConditioner:
    """Physical belt-zone jaw-closure guard, 200 ms trough depth dwell, and transit anti-drop guard.

    On the YAM Holesaw conveyor rig (``base`` -> ``grasp_site`` in ``configs/yam_holesaw_kinematics.urdf``),
    the conveyor belt runs over ``x in [0.395, 0.625] m`` at ``z = -0.052 m`` while upright 52 mm hole saws sit
    with cylinder walls in ``z in [-0.052, 0.000] m`` (and the red case sits at ``x ~ 0.285 m``):

    1. **Mid-air / rim premature-close guard**: While approaching over the belt (``x >= 0.395 m``, ``z <= 0.120 m``)
       with open jaws (``state[6] > 0.55`` and ``chunk[0, 6] > 0.50``) and before any valid in-zone grasp
       (``z <= 0.018 m`` and ``g < 0.50``), hold uncommitted rows open whenever ``grasp_site`` is still above the
       hole-saw rim ceiling (``z > 0.018 m``) so jaws never slam shut in thin air or clip the top rim on descent.
    2. **200 ms belt grasp-trough depth dwell & crisp clamp**: Mirroring ``ConveyorToolPoseMixin``, once jaws close
       in the belt grasp zone (``x >= 0.395 m``, ``z <= 0.022 m``), command full ``0.0`` closure and hold
       uncommitted closed rows at ``z_trough`` for ``round(0.20 * control_hz)`` ticks via damped ``grasp_site``
       Jacobian projection (for joint-space policies) so ``linear_4310`` jaws clamp the cylinder wall before lift.
    3. **Stateless transit-gap anti-drop bridge**: Across the narrow mid-air gap between the belt rail and the
       red case (``0.365 < x < 0.425 m``, ``z > 0.020 m``), when a grasp just triggered earlier in the chunk or
       ``linear_4310`` jaws are stalled on a grasped cylinder (``0.14 <= state[6] <= 0.62`` with closed initial
       row), hold ``0.0`` squeeze across that gap without ever latching state over the belt or over the case.
    """

    belt_min_x = 0.395
    approach_max_z = 0.250
    early_close_z_floor = 0.020
    descent_trough_z_ceiling = 0.028
    trough_z_ceiling = 0.028
    equator_z_target = -0.020
    belt_z_floor = -0.032
    belt_min_joint1 = -0.52
    belt_max_joint2 = 2.82
    empty_fist_max_g = 0.04
    grasp_close_dwell_s = 0.20
    case_release_max_x = 0.352
    case_release_max_y = 0.018
    case_fastpath_max_x = 0.385
    stalled_jaw_min = 0.075
    stalled_jaw_max = 0.64
    max_carry_s = 3.00

    def __init__(
        self,
        *,
        model_path,
        control_hz=15.0,
        base_body="base",
        tool_body="grasp_site",
        joint_names=None,
        max_joint1=None,
    ):
        import mujoco

        self._mj = mujoco
        self.control_hz = float(control_hz)
        self.max_joint1 = None if max_joint1 is None else float(max_joint1)
        names = [f"joint{i}" for i in range(1, 7)] if joint_names is None else list(joint_names)
        spec = mujoco.MjSpec.from_file(str(Path(model_path).expanduser()))
        spec.compiler.fusestatic = False
        self.model = spec.compile()
        self.base = self.model.body(base_body).id
        self.tool = self.model.body(tool_body).id
        joints = np.array([self.model.joint(name).id for name in names])
        self.qpos = self.model.jnt_qposadr[joints]
        self.dof = self.model.jnt_dofadr[joints]
        self.lower, self.upper = self.model.jnt_range[joints].T
        self._tls = threading.local()
        from _fast_tool_ik import load_fast_ik_lib

        load_fast_ik_lib()

    def _scratch(self):
        scratch = getattr(self._tls, "scratch", None)
        if scratch is None:
            scratch = (
                self._mj.MjData(self.model),
                np.zeros((3, self.model.nv)),
                np.zeros((3, self.model.nv)),
                np.empty(4),
                np.empty(3),
            )
            self._tls.scratch = scratch
        return scratch

    def pose(self, q6):
        """Return ``(pos, rot_mat)`` of ``tool_body`` in ``base_body`` frame for 6 joint angles."""
        data = self._scratch()[0]
        return self._pose(data, q6)

    def _pose(self, data, q6):
        data.qpos[self.qpos] = q6
        self._mj.mj_kinematics(self.model, data)
        r_base = data.xmat[self.base].reshape(3, 3)
        pos = r_base.T @ (data.xpos[self.tool] - data.xpos[self.base])
        rot = r_base.T @ data.xmat[self.tool].reshape(3, 3)
        return pos.copy(), rot.copy()

    def _project_z_floor(self, data, jacp, jacr, quat, vec, q6, target_pos, target_rot):
        mj = self._mj
        q = np.asarray(q6, dtype=np.float64).copy()
        w2 = np.array([1.0, 1.0, 4.0, 0.0144, 0.0144, 0.0144])
        for _ in range(3):
            pos, rot = self._pose(data, q)
            if abs(pos[2] - target_pos[2]) <= 5e-4 and np.linalg.norm(pos[:2] - target_pos[:2]) < 1e-3:
                break
            mj.mj_comPos(self.model, data)
            mj.mj_jacBody(self.model, data, jacp, jacr, self.tool)
            r_base_t = data.xmat[self.base].reshape(3, 3).T
            jp = r_base_t @ jacp[:, self.dof]
            jr = r_base_t @ jacr[:, self.dof]
            mj.mju_mat2Quat(quat, (target_rot @ rot.T).ravel())
            if quat[0] < 0:
                quat *= -1
            mj.mju_quat2Vel(vec, quat, 1.0)
            err = np.concatenate((target_pos - pos, vec))
            jac = np.vstack((jp, jr))
            jw = jac * w2[:, None]
            lhs = jac.T @ jw + 2e-3 * np.eye(6)
            dq = np.clip(np.linalg.solve(lhs, jw.T @ err), -0.15, 0.15)
            q = np.clip(q + dq, self.lower, self.upper)
        return q

    def reset(self):
        """Reset episode-scoped carry timer."""
        self._tls.carry_chunks = 0
        self._tls.carry_ticks = 0
        self._tls.dwell_rem_ticks = 0
        self._tls.dwell_z = self.equator_z_target

    def _in_case_drop_zone(self, pt):
        return float(pt[0]) <= self.case_release_max_x and float(pt[1]) <= self.case_release_max_y

    def condition(self, chunk, state, *, control_hz=None, prefix_len=0, episode_start=False, project_z=True):
        arr = np.asarray(chunk, dtype=np.float32)
        if episode_start:
            self.reset()
        if (
            arr.ndim != 2
            or len(arr) == 0
            or arr.shape[1] < 7
            or state is None
            or len(state) < 7
            or not np.isfinite(arr).all()
            or not np.isfinite(state[:7]).all()
        ):
            return chunk
        hz = self.control_hz if control_hz is None else float(control_hz)
        meas_g = float(state[6])
        p_len = max(0, int(prefix_len))

        out = None
        if self.max_joint1 is not None and np.any(arr[p_len:, 0] > self.max_joint1):
            out = arr.copy()
            out[p_len:, 0] = np.minimum(out[p_len:, 0], self.max_joint1)
            arr = out

        carry_chunks = int(getattr(self._tls, "carry_chunks", 0))
        carry_ticks = int(getattr(self._tls, "carry_ticks", 0))
        max_carry_ticks = max(12, int(round(self.max_carry_s * hz)))
        upper_g = 0.97 if carry_chunks == 1 else self.stalled_jaw_max
        min_g = 0.0 if carry_chunks == 1 else self.stalled_jaw_min
        if not (min_g <= meas_g <= upper_g) or carry_ticks > max_carry_ticks:
            # Jaws closed on empty air (< 0.075), never started closing (> 0.85), reopened (> 0.64), or hit cap.
            carry_chunks = 0
            carry_ticks = 0
            self._tls.carry_chunks = 0
            self._tls.carry_ticks = 0
            self._tls.dwell_rem_ticks = 0

        # Fast path when parked near home (joint2 < 0.55 rad cannot reach belt or transit corridor).
        if carry_chunks == 0 and float(state[1]) < 0.55 and float(np.max(arr[:, 1])) < 0.55:
            return arr

        data, jacp, jacr, quat, vec = self._scratch()
        from _fast_tool_ik import eval_poses_batch_fast, project_z_floor_batch_fast

        use_fast_c = type(self)._pose is ConveyorJointConditioner._pose
        batch_fk = None
        if use_fast_c:
            q_all = np.empty((len(arr) + 1, 6), dtype=np.float64)
            q_all[0] = state[:6]
            q_all[1:] = arr[:, :6]
            batch_fk = eval_poses_batch_fast(self, data, q_all)

        if batch_fk is not None:
            meas_pos = batch_fk[0][0]
            pos = batch_fk[0][1:]
            rots = batch_fk[1][1:]
        else:
            meas_pos, _ = self._pose(data, state[:6])
            poses = [self._pose(data, row[:6]) for row in arr]
            pos = np.array([p for p, _ in poses])
            rots = [r for _, r in poses]

        if self._in_case_drop_zone(meas_pos):
            carry_chunks = 0
            carry_ticks = 0
            self._tls.carry_chunks = 0
            self._tls.carry_ticks = 0
            self._tls.dwell_rem_ticks = 0
            # Crisp red-case release: once inside the red case drop zone, if the policy starts opening (> 0.60)
            # while jaws were closed/stalled (< 0.65), open cleanly (>= 0.95) so jaws never oscillate half-closed
            # over the case for multiple chunks or re-close mid-air on the return swing back to the belt.
            if meas_g < 0.65 and p_len < len(arr) and float(np.max(arr[p_len:, 6])) > 0.60:
                if out is None:
                    out = arr.copy()
                out[p_len:, 6] = np.maximum(out[p_len:, 6], 0.95)
                return out

        if carry_chunks == 0 and meas_pos[0] < self.case_fastpath_max_x and float(np.max(pos[:, 0])) < self.belt_min_x:
            return arr

        if out is None:
            out = arr.copy()

        # 0) Prevent chasing missed saws off the downstream end of the belt (joint1 < -0.52 / joint2 > 2.82)
        #    and prevent jamming finger pads into the moving belt surface (grasp_site z < -0.032 m).
        if carry_chunks == 0:
            for r in range(p_len, len(out)):
                if pos[r, 0] >= self.belt_min_x and (
                    out[r, 0] < self.belt_min_joint1 or out[r, 1] > self.belt_max_joint2
                ):
                    out[r, 0] = max(float(out[r, 0]), self.belt_min_joint1)
                    out[r, 1] = min(float(out[r, 1]), self.belt_max_joint2)
                    pos[r], rots[r] = self._pose(data, out[r, :6])
        if project_z:
            use_fast_pz = use_fast_c and type(self)._project_z_floor is ConveyorJointConditioner._project_z_floor
            sub_idx = (
                p_len + np.flatnonzero((pos[p_len:, 0] >= self.belt_min_x) & (pos[p_len:, 2] < self.belt_z_floor))
                if p_len < len(out)
                else np.empty(0, dtype=np.int64)
            )
            if len(sub_idx):
                t_pos_batch = pos[sub_idx].copy()
                t_pos_batch[:, 2] = self.belt_z_floor
                t_rot_batch = np.asarray([rots[i] for i in sub_idx], dtype=np.float64)
                fast_res = (
                    project_z_floor_batch_fast(self, data, out[sub_idx, :6], t_pos_batch, t_rot_batch)
                    if use_fast_pz
                    else None
                )
                if fast_res is not None:
                    out[sub_idx, :6] = fast_res[0].astype(np.float32)
                    pos[sub_idx] = fast_res[1]
                    if isinstance(rots, np.ndarray):
                        rots[sub_idx] = fast_res[2]
                    else:
                        for k, r in enumerate(sub_idx):
                            rots[r] = fast_res[2][k]
                else:
                    for k, r in enumerate(sub_idx):
                        out[r, :6] = self._project_z_floor(
                            data, jacp, jacr, quat, vec, out[r, :6], t_pos_batch[k], t_rot_batch[k]
                        ).astype(np.float32)
                        pos[r], rots[r] = self._pose(data, out[r, :6])

        # 0b) Empty-fist deadlock breaker over the belt: if jaws slammed completely shut on thin air
        #     (meas_g < 0.04) over the belt AND the entire predicted chunk stays latched shut (< 0.25),
        #     reopen uncommitted belt rows so autoregressive policies never bulldoze saws closed.
        if (
            carry_chunks == 0
            and meas_g < self.empty_fist_max_g
            and meas_pos[0] >= self.belt_min_x
            and float(np.max(out[:, 6])) < 0.25
        ):
            for r in range(p_len, len(out)):
                if pos[r, 0] >= self.belt_min_x:
                    out[r, 6] = max(float(out[r, 6]), 0.96)
            return out

        # 1) High-belt premature close guard when approaching over the belt with open jaws (meas_g > 0.66)
        #    OR swinging back from the case/transit zone onto the belt (meas_pos[0] < belt_min_x).
        if (
            carry_chunks == 0
            and (meas_g > 0.66 or meas_pos[0] < self.belt_min_x)
            and meas_pos[2] <= self.approach_max_z
        ):
            open_val = float(np.clip(max(float(meas_g), float(out[0, 6]), 0.95), 0.95, 1.0))
            def _valid_belt_close_row(r_idx):
                if pos[r_idx, 0] < self.belt_min_x or out[r_idx, 6] >= 0.50:
                    return False
                if pos[r_idx, 2] <= self.early_close_z_floor:
                    return True
                return (
                    pos[r_idx, 2] <= self.descent_trough_z_ceiling
                    and pos[r_idx, 2] <= float(np.min(pos[: r_idx + 1, 2])) + 0.003
                )

            grasped_in_prefix = any(_valid_belt_close_row(r) for r in range(min(p_len, len(out))))
            if not grasped_in_prefix:
                for r in range(p_len, len(out)):
                    if _valid_belt_close_row(r):
                        break
                    if pos[r, 0] >= self.belt_min_x and pos[r, 2] > self.early_close_z_floor and out[r, 6] < 0.75:
                        out[r, 6] = max(float(out[r, 6]), open_val)

        # 2) 240 ms belt grasp-trough depth dwell, equator seating, & closed-loop completion across chunk boundary.
        dwell = max(0, int(round(self.grasp_close_dwell_s * hz)))
        dwell_rem = int(getattr(self._tls, "dwell_rem_ticks", 0)) if carry_chunks > 0 else 0
        needs_seat = (
            carry_chunks == 1
            and p_len < len(out)
            and float(out[p_len, 6]) < 0.65
            and (dwell_rem > 0 or meas_pos[2] > -0.012 or meas_g > 0.60)
        )
        if needs_seat and meas_pos[0] >= self.belt_min_x - 0.02:
            z_hold = float(getattr(self._tls, "dwell_z", self.equator_z_target))
            hold_rows = max(dwell_rem, max(2, int(round(0.18 * hz))))
            end_rem = min(len(out), p_len + hold_rows)
            rem_proj_idx = []
            for r in range(p_len, end_rem):
                out[r, 6] = min(float(out[r, 6]), 0.0)
                if project_z and pos[r, 0] >= self.belt_min_x - 0.02 and pos[r, 2] > z_hold + 0.002:
                    rem_proj_idx.append(r)
            if rem_proj_idx:
                r_idx = np.asarray(rem_proj_idx, dtype=np.int64)
                t_pos_r = pos[r_idx].copy()
                t_pos_r[:, 2] = z_hold
                t_rot_r = np.asarray([rots[i] for i in r_idx], dtype=np.float64)
                use_fast_pz = use_fast_c and type(self)._project_z_floor is ConveyorJointConditioner._project_z_floor
                fast_res = (
                    project_z_floor_batch_fast(self, data, out[r_idx, :6], t_pos_r, t_rot_r)
                    if use_fast_pz
                    else None
                )
                if fast_res is not None:
                    out[r_idx, :6] = fast_res[0].astype(np.float32)
                    pos[r_idx] = fast_res[1]
                else:
                    for k, r in enumerate(r_idx):
                        out[r, :6] = self._project_z_floor(
                            data, jacp, jacr, quat, vec, out[r, :6], t_pos_r[k], t_rot_r[k]
                        ).astype(np.float32)
                        pos[r], rots[r] = self._pose(data, out[r, :6])
            self._tls.dwell_rem_ticks = 0

        grasp_triggered_row = None
        if dwell > 0 and carry_chunks == 0 and (out[0, 6] > 0.35 or meas_g > 0.45):
            closed_idx = np.where(
                (out[:, 6] < 0.45) & (pos[:, 0] >= self.belt_min_x) & (pos[:, 2] <= self.trough_z_ceiling)
            )[0]
            if len(closed_idx) and float(np.min(out[int(closed_idx[0]):, 6])) < 0.32:
                c0 = int(closed_idx[0])
                end = min(len(out), c0 + dwell + 1)
                aborted = False
                win_start = max(0, c0 - max(2, dwell))
                trough_row = win_start + int(np.argmin(pos[win_start:end, 2]))
                z_trough = float(np.clip(min(float(pos[trough_row, 2]), self.equator_z_target), self.belt_z_floor, 0.0))
                dwell_proj_idx = []
                for r in range(max(c0, p_len), end):
                    if out[r, 6] >= 0.65:
                        aborted = True
                        break
                    out[r, 6] = min(float(out[r, 6]), 0.0)
                    if project_z and pos[r, 2] > z_trough + 0.002:
                        dwell_proj_idx.append(r)
                if dwell_proj_idx:
                    d_idx = np.asarray(dwell_proj_idx, dtype=np.int64)
                    t_pos_d = pos[d_idx].copy()
                    t_pos_d[:, 2] = z_trough
                    t_rot_d = np.asarray([rots[i] for i in d_idx], dtype=np.float64)
                    use_fast_pz = use_fast_c and type(self)._project_z_floor is ConveyorJointConditioner._project_z_floor
                    fast_res = (
                        project_z_floor_batch_fast(self, data, out[d_idx, :6], t_pos_d, t_rot_d)
                        if use_fast_pz
                        else None
                    )
                    if fast_res is not None:
                        out[d_idx, :6] = fast_res[0].astype(np.float32)
                    else:
                        for k, r in enumerate(d_idx):
                            out[r, :6] = self._project_z_floor(
                                data, jacp, jacr, quat, vec, out[r, :6], t_pos_d[k], t_rot_d[k]
                            ).astype(np.float32)
                if not aborted and not (p_len < len(out) and out[p_len, 6] >= 0.65 and c0 < p_len):
                    grasp_triggered_row = c0
                    applied_dwell = max(0, len(out) - 2 - c0)
                    self._tls.dwell_rem_ticks = max(0, dwell - applied_dwell)
                    self._tls.dwell_z = z_trough

        # 3) Time-bounded force-closure carry guard: hold jaws shut while lifting/swinging a physically
        #    stalled cylinder (0.13 <= meas_g <= 0.60) until reaching the red-case interior (x <= 0.352, y <= 0.018).
        if grasp_triggered_row is not None or carry_chunks > 0:
            step_ticks = max(1, min(len(out), 8 if p_len == 0 else max(4, len(out) - p_len)))
            if grasp_triggered_row is not None:
                self._tls.carry_chunks = 1
                self._tls.carry_ticks = max(1, len(out) - grasp_triggered_row)
                start_r = max(p_len, grasp_triggered_row)
            else:
                self._tls.carry_chunks = carry_chunks + 1
                self._tls.carry_ticks = carry_ticks + step_ticks
                start_r = p_len
            for r in range(start_r, len(out)):
                if self._in_case_drop_zone(pos[r]):
                    if out[r, 6] > 0.50:
                        self._tls.carry_chunks = 0
                        self._tls.carry_ticks = 0
                    break
                out[r, 6] = min(float(out[r, 6]), 0.0)
        return out
