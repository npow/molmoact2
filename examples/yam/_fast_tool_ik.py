"""Compiled C box-constrained Levenberg-Marquardt IK kernel over ``libmujoco``.

Executes the exact ``ToolPoseActions._solve`` / ``_damped_solve`` mathematics (including
gimbal-lock damping, step regularization, home-stop acceptance, and 3-tier LM fallback)
for an entire action chunk in a single GIL-free C call (~0.25 ms for 24 rows on Thor vs
~9-11 ms in Python), delegating any non-LM edge row back to ``scipy.optimize.least_squares``
so reachability and numerical behavior remain identical.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import mujoco
import numpy as np

_BUILD_LOCK = threading.Lock()
_LIB_HANDLE = None
_LIB_FAILED = False

_C_SOURCE = r"""
#include <math.h>
#include <string.h>
#include <mujoco/mujoco.h>

typedef struct {
    int base_id;
    int tool_id;
    int qpos_adr[6];
    int dof_adr[6];
    double global_lower[6];
    double global_upper[6];
    double max_step;
    double first_row_max_step;
    double position_tolerance;
    double rotation_tolerance;
    double accept_norm;
    double sub_stop_accept_norm;  /* negative if None */
    double gimbal_cos_threshold;
    double gimbal_lever_threshold;
    double gimbal_stiffness_m;
    double gimbal_pitch_floor;
    double step_regularization;
    int has_working_mount;
    double working_mount[3];
    int has_frame_transform;
    double frame_rotation[9];
    double frame_translation[3];
} IkParams;

static void eval_pose(
    const mjModel* m,
    mjData* d,
    const IkParams* p,
    const double joints[6],
    double out_pos[3],
    double out_rot[9]
) {
    for (int i = 0; i < 6; ++i) {
        d->qpos[p->qpos_adr[i]] = joints[i];
    }
    mj_kinematics(m, d);

    const mjtNum* b_pos = d->xpos + 3 * p->base_id;
    const mjtNum* t_pos = d->xpos + 3 * p->tool_id;
    const mjtNum* b_mat = d->xmat + 9 * p->base_id;
    const mjtNum* t_mat = d->xmat + 9 * p->tool_id;

    double off[3] = {
        t_pos[0] - b_pos[0],
        t_pos[1] - b_pos[1],
        t_pos[2] - b_pos[2]
    };

    double pos_b[3];
    double rot_b[9];
    /* b_mat^T * off and b_mat^T * t_mat */
    for (int r = 0; r < 3; ++r) {
        pos_b[r] = b_mat[0 * 3 + r] * off[0]
                 + b_mat[1 * 3 + r] * off[1]
                 + b_mat[2 * 3 + r] * off[2];
        if (p->has_working_mount) {
            pos_b[r] += p->working_mount[r];
        }
        for (int c = 0; c < 3; ++c) {
            rot_b[r * 3 + c] = b_mat[0 * 3 + r] * t_mat[0 * 3 + c]
                             + b_mat[1 * 3 + r] * t_mat[1 * 3 + c]
                             + b_mat[2 * 3 + r] * t_mat[2 * 3 + c];
        }
    }

    if (!p->has_frame_transform) {
        for (int i = 0; i < 3; ++i) out_pos[i] = pos_b[i];
        for (int i = 0; i < 9; ++i) out_rot[i] = rot_b[i];
        return;
    }

    const double* fr = p->frame_rotation;
    for (int r = 0; r < 3; ++r) {
        out_pos[r] = fr[r * 3 + 0] * pos_b[0]
                   + fr[r * 3 + 1] * pos_b[1]
                   + fr[r * 3 + 2] * pos_b[2]
                   + p->frame_translation[r];
        for (int c = 0; c < 3; ++c) {
            out_rot[r * 3 + c] = fr[r * 3 + 0] * rot_b[0 * 3 + c]
                               + fr[r * 3 + 1] * rot_b[1 * 3 + c]
                               + fr[r * 3 + 2] * rot_b[2 * 3 + c];
        }
    }
}

static void eval_residual(
    const mjModel* m,
    mjData* d,
    const IkParams* p,
    const double target_pos[3],
    const double target_rot[9],
    double inv_pos,
    double inv_rot,
    const double joints[6],
    double out_err[6]
) {
    double pos[3];
    double rot[9];
    eval_pose(m, d, p, joints, pos, rot);

    out_err[0] = (target_pos[0] - pos[0]) * inv_pos;
    out_err[1] = (target_pos[1] - pos[1]) * inv_pos;
    out_err[2] = (target_pos[2] - pos[2]) * inv_pos;

    /* r_diff = target_rot * rot^T */
    mjtNum r_diff[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            r_diff[r * 3 + c] = target_rot[r * 3 + 0] * rot[c * 3 + 0]
                              + target_rot[r * 3 + 1] * rot[c * 3 + 1]
                              + target_rot[r * 3 + 2] * rot[c * 3 + 2];
        }
    }
    mjtNum quat[4];
    mjtNum vec[3];
    mju_mat2Quat(quat, r_diff);
    if (quat[0] < 0.0) {
        quat[0] = -quat[0];
        quat[1] = -quat[1];
        quat[2] = -quat[2];
        quat[3] = -quat[3];
    }
    mju_quat2Vel(vec, quat, 1.0);
    out_err[3] = vec[0] * inv_rot;
    out_err[4] = vec[1] * inv_rot;
    out_err[5] = vec[2] * inv_rot;
}

static void eval_jacobian(
    const mjModel* m,
    mjData* d,
    const IkParams* p,
    const double joints[6],
    int kinematics_current,
    mjtNum* jacp_buf,
    mjtNum* jacr_buf,
    double out_jp[18],
    double out_jr[18]
) {
    if (!kinematics_current) {
        for (int i = 0; i < 6; ++i) {
            d->qpos[p->qpos_adr[i]] = joints[i];
        }
        mj_kinematics(m, d);
    }
    mj_comPos(m, d);
    int nv = m->nv;
    memset(jacp_buf, 0, sizeof(mjtNum) * 3 * nv);
    memset(jacr_buf, 0, sizeof(mjtNum) * 3 * nv);
    mj_jacBody(m, d, jacp_buf, jacr_buf, p->tool_id);

    const mjtNum* b_mat = d->xmat + 9 * p->base_id;
    double jp_b[18];
    double jr_b[18];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 6; ++c) {
            int dof = p->dof_adr[c];
            jp_b[r * 6 + c] = b_mat[0 * 3 + r] * jacp_buf[0 * nv + dof]
                            + b_mat[1 * 3 + r] * jacp_buf[1 * nv + dof]
                            + b_mat[2 * 3 + r] * jacp_buf[2 * nv + dof];
            jr_b[r * 6 + c] = b_mat[0 * 3 + r] * jacr_buf[0 * nv + dof]
                            + b_mat[1 * 3 + r] * jacr_buf[1 * nv + dof]
                            + b_mat[2 * 3 + r] * jacr_buf[2 * nv + dof];
        }
    }

    if (!p->has_frame_transform) {
        memcpy(out_jp, jp_b, sizeof(double) * 18);
        memcpy(out_jr, jr_b, sizeof(double) * 18);
        return;
    }

    const double* fr = p->frame_rotation;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 6; ++c) {
            out_jp[r * 6 + c] = fr[r * 3 + 0] * jp_b[0 * 6 + c]
                              + fr[r * 3 + 1] * jp_b[1 * 6 + c]
                              + fr[r * 3 + 2] * jp_b[2 * 6 + c];
            out_jr[r * 6 + c] = fr[r * 3 + 0] * jr_b[0 * 6 + c]
                              + fr[r * 3 + 1] * jr_b[1 * 6 + c]
                              + fr[r * 3 + 2] * jr_b[2 * 6 + c];
        }
    }
}

static void gimbal_weights(
    const IkParams* p,
    const double jp[18],
    const double jr[18],
    const double joints[6],
    double* out_w0,
    double* out_w3
) {
    *out_w0 = 0.0;
    *out_w3 = 0.0;
    if (p->gimbal_stiffness_m <= 0.0) return;
    double cos_04 = jr[0 * 6 + 0] * jr[0 * 6 + 4]
                  + jr[1 * 6 + 0] * jr[1 * 6 + 4]
                  + jr[2 * 6 + 0] * jr[2 * 6 + 4];
    double abs_cos = fabs(cos_04);
    if (abs_cos <= p->gimbal_cos_threshold) return;
    const double inv_sqrt2 = 0.7071067811865475;
    double sign = (cos_04 > 0.0) ? -1.0 : 1.0;
    double dp0 = (jp[0 * 6 + 0] + sign * jp[0 * 6 + 4]) * inv_sqrt2;
    double dp1 = (jp[1 * 6 + 0] + sign * jp[1 * 6 + 4]) * inv_sqrt2;
    double dp2 = (jp[2 * 6 + 0] + sign * jp[2 * 6 + 4]) * inv_sqrt2;
    double dr0 = (jr[0 * 6 + 0] + sign * jr[0 * 6 + 4]) * inv_sqrt2;
    double dr1 = (jr[1 * 6 + 0] + sign * jr[1 * 6 + 4]) * inv_sqrt2;
    double dr2 = (jr[2 * 6 + 0] + sign * jr[2 * 6 + 4]) * inv_sqrt2;
    double norm_dp = sqrt(dp0 * dp0 + dp1 * dp1 + dp2 * dp2);
    double norm_dr = sqrt(dr0 * dr0 + dr1 * dr1 + dr2 * dr2);
    double lever = hypot(norm_dp, 0.1 * norm_dr);
    if (lever >= p->gimbal_lever_threshold) return;
    double denom = 0.985 - p->gimbal_cos_threshold;
    if (denom < 1e-6) denom = 1e-6;
    double alpha_cos = (abs_cos - p->gimbal_cos_threshold) / denom;
    if (alpha_cos > 1.0) alpha_cos = 1.0;
    double alpha_lever = 1.0 - lever / p->gimbal_lever_threshold;
    double w0 = (p->gimbal_stiffness_m / p->position_tolerance) * alpha_cos * alpha_lever;
    double w3 = (joints[1] <= p->global_lower[1] + 0.015) ? (0.35 * w0) : 0.0;
    *out_w0 = w0;
    *out_w3 = w3;
}

static int solve_linear_kxk(int k, double A[36], const double b[6], double x[6]) {
    double M[6][7];
    for (int r = 0; r < k; ++r) {
        for (int c = 0; c < k; ++c) {
            M[r][c] = A[r * k + c];
        }
        M[r][k] = -b[r];
    }
    for (int piv = 0; piv < k; ++piv) {
        int best = piv;
        double max_val = fabs(M[piv][piv]);
        for (int r = piv + 1; r < k; ++r) {
            double v = fabs(M[r][piv]);
            if (v > max_val) {
                max_val = v;
                best = r;
            }
        }
        if (max_val < 1e-15) return 0;
        if (best != piv) {
            for (int c = piv; c <= k; ++c) {
                double tmp = M[piv][c];
                M[piv][c] = M[best][c];
                M[best][c] = tmp;
            }
        }
        double inv_diag = 1.0 / M[piv][piv];
        for (int r = piv + 1; r < k; ++r) {
            double factor = M[r][piv] * inv_diag;
            for (int c = piv + 1; c <= k; ++c) {
                M[r][c] -= factor * M[piv][c];
            }
        }
    }
    for (int r = k - 1; r >= 0; --r) {
        double sum = M[r][k];
        for (int c = r + 1; c < k; ++c) {
            sum -= M[r][c] * x[c];
        }
        x[r] = sum / M[r][r];
    }
    return 1;
}

static inline int is_converged(const double err[6], double pos_lim, double rot_lim) {
    double ep = err[0] * err[0] + err[1] * err[1] + err[2] * err[2];
    double er = err[3] * err[3] + err[4] * err[4] + err[5] * err[5];
    return (ep <= pos_lim) && (er <= rot_lim);
}

static double eval_objective(
    const double err[6],
    const double q[6],
    const double start[6],
    double ws2,
    double w0,
    double w3,
    double q0_ref,
    double q3_ref
) {
    double val = 0.0;
    for (int i = 0; i < 6; ++i) val += err[i] * err[i];
    if (ws2 > 0.0) {
        double dq2 = 0.0;
        for (int i = 0; i < 6; ++i) {
            double d = q[i] - start[i];
            dq2 += d * d;
        }
        val += ws2 * dq2;
    }
    if (w0 > 0.0) {
        double r0 = w0 * (q[0] - q0_ref);
        val += r0 * r0;
        if (w3 > 0.0 && q[3] < q3_ref) {
            double r3 = w3 * (q[3] - q3_ref);
            val += r3 * r3;
        }
    }
    return val;
}

static int damped_solve(
    const mjModel* m,
    mjData* d,
    const IkParams* p,
    const double target_pos[3],
    const double target_rot[9],
    const double start[6],
    const double lower[6],
    const double upper[6],
    const double start_error[6],
    const double first_jp[18],
    const double first_jr[18],
    double w0,
    double w3,
    double step_weight,
    mjtNum* jacp_buf,
    mjtNum* jacr_buf,
    double out_joints[6]
) {
    double inv_pos = 1.0 / p->position_tolerance;
    double inv_rot = 1.0 / p->rotation_tolerance;
    double rot_accept = p->accept_norm * p->accept_norm;
    double sub_norm = (p->sub_stop_accept_norm >= 0.0) ? p->sub_stop_accept_norm : p->accept_norm;
    double sub_accept = sub_norm * sub_norm;
    double ws2 = (step_weight > 0.0) ? (step_weight * step_weight) : 0.0;
    double q0_ref = 0.0;
    if (w0 > 0.0) {
        q0_ref = 0.0;
        if (q0_ref < lower[0]) q0_ref = lower[0];
        if (q0_ref > upper[0]) q0_ref = upper[0];
    }
    double q3_ref = 0.0;
    if (w3 > 0.0) {
        q3_ref = p->gimbal_pitch_floor;
        if (q3_ref < lower[3]) q3_ref = lower[3];
        if (q3_ref > upper[3]) q3_ref = upper[3];
    }

    double joints[6];
    double error[6];
    memcpy(joints, start, sizeof(double) * 6);
    memcpy(error, start_error, sizeof(double) * 6);
    double cost = eval_objective(error, joints, start, ws2, w0, w3, q0_ref, q3_ref);
    int kinematics_current = 1;
    double damping = 1e-2;

    double jp[18], jr[18], jac[36];

    for (int iter_idx = 0; iter_idx < 25; ++iter_idx) {
        if (w0 <= 0.0 && ws2 <= 0.0 && is_converged(error, 0.01, 0.01)) {
            break;
        }
        if (iter_idx == 0 && first_jp != NULL) {
            memcpy(jp, first_jp, sizeof(double) * 18);
            memcpy(jr, first_jr, sizeof(double) * 18);
        } else {
            eval_jacobian(m, d, p, joints, kinematics_current, jacp_buf, jacr_buf, jp, jr);
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 6; ++c) {
                jac[r * 6 + c] = (-inv_pos) * jp[r * 6 + c];
                jac[(r + 3) * 6 + c] = (-inv_rot) * jr[r * 6 + c];
            }
        }
        double gradient[6] = {0, 0, 0, 0, 0, 0};
        for (int c = 0; c < 6; ++c) {
            double g = 0.0;
            for (int r = 0; r < 6; ++r) {
                g += jac[r * 6 + c] * error[r];
            }
            if (ws2 > 0.0) {
                g += ws2 * (joints[c] - start[c]);
            }
            gradient[c] = g;
        }
        int sub_stop_droop = (w3 > 0.0) && (joints[3] < q3_ref);
        if (w0 > 0.0) {
            gradient[0] += w0 * w0 * (joints[0] - q0_ref);
            if (sub_stop_droop) {
                gradient[3] += w3 * w3 * (joints[3] - q3_ref);
            }
        }

        int free_idx[6];
        int n_free = 0;
        double max_grad = 0.0;
        for (int c = 0; c < 6; ++c) {
            int clamped = ((joints[c] <= lower[c] + 1e-9) && (gradient[c] > 0.0))
                       || ((joints[c] >= upper[c] - 1e-9) && (gradient[c] < 0.0));
            if (!clamped) {
                free_idx[n_free++] = c;
                double ag = fabs(gradient[c]);
                if (ag > max_grad) max_grad = ag;
            }
        }
        if (n_free == 0 || max_grad < 1e-3) {
            break;
        }

        double normal[36];
        double sub_g[6];
        for (int a = 0; a < n_free; ++a) {
            int ca = free_idx[a];
            sub_g[a] = gradient[ca];
            for (int b = 0; b < n_free; ++b) {
                int cb = free_idx[b];
                double s = 0.0;
                for (int r = 0; r < 6; ++r) {
                    s += jac[r * 6 + ca] * jac[r * 6 + cb];
                }
                normal[a * n_free + b] = s;
            }
            if (ws2 > 0.0) {
                normal[a * n_free + a] += ws2;
            }
            if (w0 > 0.0) {
                if (ca == 0) normal[a * n_free + a] += w0 * w0;
                if (sub_stop_droop && ca == 3) normal[a * n_free + a] += w3 * w3;
            }
        }
        double diagonal[6];
        for (int a = 0; a < n_free; ++a) {
            diagonal[a] = normal[a * n_free + a] + 1e-9;
        }

        int accepted = 0;
        for (int tr = 0; tr < 8; ++tr) {
            double lhs[36];
            memcpy(lhs, normal, sizeof(double) * n_free * n_free);
            for (int a = 0; a < n_free; ++a) {
                lhs[a * n_free + a] += damping * diagonal[a];
            }
            double step_free[6];
            if (!solve_linear_kxk(n_free, lhs, sub_g, step_free)) {
                damping *= 10.0;
                kinematics_current = 0;
                continue;
            }
            double trial[6];
            memcpy(trial, joints, sizeof(double) * 6);
            for (int a = 0; a < n_free; ++a) {
                int ca = free_idx[a];
                double v = joints[ca] + step_free[a];
                if (v < lower[ca]) v = lower[ca];
                if (v > upper[ca]) v = upper[ca];
                trial[ca] = v;
            }
            double trial_err[6];
            eval_residual(m, d, p, target_pos, target_rot, inv_pos, inv_rot, trial, trial_err);
            double trial_cost = eval_objective(trial_err, trial, start, ws2, w0, w3, q0_ref, q3_ref);
            if (trial_cost < cost) {
                double step_inf = 0.0;
                for (int i = 0; i < 6; ++i) {
                    double dqi = fabs(trial[i] - joints[i]);
                    if (dqi > step_inf) step_inf = dqi;
                }
                memcpy(joints, trial, sizeof(double) * 6);
                memcpy(error, trial_err, sizeof(double) * 6);
                cost = trial_cost;
                kinematics_current = 1;
                damping *= 0.3;
                if (damping < 1e-9) damping = 1e-9;
                int on_stop = (joints[1] <= p->global_lower[1] + 0.05);
                if (step_inf < 1e-4 && is_converged(error, on_stop ? sub_accept : rot_accept, rot_accept)) {
                    memcpy(out_joints, joints, sizeof(double) * 6);
                    return 1;
                }
                accepted = 1;
                break;
            }
            damping *= 10.0;
            kinematics_current = 0;
        }
        if (!accepted) {
            break;
        }
    }

    int on_home_stop = (joints[1] <= p->global_lower[1] + 0.05);
    double pos_accept = on_home_stop ? sub_accept : rot_accept;
    if (is_converged(error, pos_accept, rot_accept)) {
        memcpy(out_joints, joints, sizeof(double) * 6);
        return 1;
    }
    return 0;
}

/* Returns number of rows solved in C.
 * status_out:
 *   0 = all N rows solved
 *   1 = stopped at row `solved` because LM did not converge (caller should run scipy least_squares fallback)
 *   2 = stopped at row `solved` because lower >= upper (unreachable bound)
 */
int solve_pose_chunk_c(
    uintptr_t model_addr,
    uintptr_t data_addr,
    const IkParams* p,
    int n_rows,
    const double* target_positions,  /* (n_rows, 3) */
    const double* target_rotations,  /* (n_rows, 9) */
    const double initial_joints[6],
    int first_row_uses_first_max_step,
    double* out_joints,              /* (n_rows, 6) */
    int* status_out
) {
    const mjModel* m = (const mjModel*)model_addr;
    mjData* d = (mjData*)data_addr;
    int nv = m->nv;
    mjtNum jacp_stack[192];
    mjtNum jacr_stack[192];
    mjtNum* jacp = (nv <= 64) ? jacp_stack : (mjtNum*)mju_malloc(sizeof(mjtNum) * 3 * nv);
    mjtNum* jacr = (nv <= 64) ? jacr_stack : (mjtNum*)mju_malloc(sizeof(mjtNum) * 3 * nv);

    double inv_pos = 1.0 / p->position_tolerance;
    double inv_rot = 1.0 / p->rotation_tolerance;
    double prev[6];
    memcpy(prev, initial_joints, sizeof(double) * 6);
    *status_out = 0;

    int solved = 0;
    for (int row = 0; row < n_rows; ++row) {
        double max_s = p->max_step;
        if (row == 0 && first_row_uses_first_max_step && p->first_row_max_step > max_s) {
            max_s = p->first_row_max_step;
        }
        double lower[6], upper[6], start[6];
        for (int j = 0; j < 6; ++j) {
            double lo = prev[j] - max_s;
            if (p->global_lower[j] > lo) lo = p->global_lower[j];
            double hi = prev[j] + max_s;
            if (p->global_upper[j] < hi) hi = p->global_upper[j];
            if (lo >= hi) {
                *status_out = 2;
                if (nv > 64) { mju_free(jacp); mju_free(jacr); }
                return solved;
            }
            lower[j] = lo;
            upper[j] = hi;
            double sj = prev[j];
            if (sj < lo) sj = lo;
            if (sj > hi) sj = hi;
            start[j] = sj;
        }

        const double* t_pos = target_positions + 3 * row;
        const double* t_rot = target_rotations + 9 * row;
        double start_err[6];
        eval_residual(m, d, p, t_pos, t_rot, inv_pos, inv_rot, start, start_err);
        if (is_converged(start_err, 1.0, 1.0)) {
            memcpy(prev, start, sizeof(double) * 6);
            memcpy(out_joints + 6 * row, start, sizeof(double) * 6);
            ++solved;
            continue;
        }

        double first_jp[18], first_jr[18];
        eval_jacobian(m, d, p, start, 1, jacp, jacr, first_jp, first_jr);
        double w0 = 0.0, w3 = 0.0;
        gimbal_weights(p, first_jp, first_jr, start, &w0, &w3);
        double ws = p->step_regularization;

        double candidate[6];
        int ok = 0;
        if (w0 > 0.0 || ws > 0.0) {
            ok = damped_solve(m, d, p, t_pos, t_rot, start, lower, upper, start_err,
                              first_jp, first_jr, w0, w3, ws, jacp, jacr, candidate);
            if (!ok && w0 > 0.0 && ws > 0.0) {
                ok = damped_solve(m, d, p, t_pos, t_rot, start, lower, upper, start_err,
                                  first_jp, first_jr, w0, w3, 0.0, jacp, jacr, candidate);
            }
        }
        if (!ok) {
            ok = damped_solve(m, d, p, t_pos, t_rot, start, lower, upper, start_err,
                              first_jp, first_jr, 0.0, 0.0, 0.0, jacp, jacr, candidate);
        }
        if (!ok) {
            *status_out = 1;
            if (nv > 64) { mju_free(jacp); mju_free(jacr); }
            return solved;
        }
        memcpy(prev, candidate, sizeof(double) * 6);
        memcpy(out_joints + 6 * row, candidate, sizeof(double) * 6);
        ++solved;
    }

    if (nv > 64) {
        mju_free(jacp);
        mju_free(jacr);
    }
    return solved;
}
"""


class _IkParams(ctypes.Structure):
    _fields_ = [
        ("base_id", ctypes.c_int),
        ("tool_id", ctypes.c_int),
        ("qpos_adr", ctypes.c_int * 6),
        ("dof_adr", ctypes.c_int * 6),
        ("global_lower", ctypes.c_double * 6),
        ("global_upper", ctypes.c_double * 6),
        ("max_step", ctypes.c_double),
        ("first_row_max_step", ctypes.c_double),
        ("position_tolerance", ctypes.c_double),
        ("rotation_tolerance", ctypes.c_double),
        ("accept_norm", ctypes.c_double),
        ("sub_stop_accept_norm", ctypes.c_double),
        ("gimbal_cos_threshold", ctypes.c_double),
        ("gimbal_lever_threshold", ctypes.c_double),
        ("gimbal_stiffness_m", ctypes.c_double),
        ("gimbal_pitch_floor", ctypes.c_double),
        ("step_regularization", ctypes.c_double),
        ("has_working_mount", ctypes.c_int),
        ("working_mount", ctypes.c_double * 3),
        ("has_frame_transform", ctypes.c_int),
        ("frame_rotation", ctypes.c_double * 9),
        ("frame_translation", ctypes.c_double * 3),
    ]


def load_fast_ik_lib():
    """Compile (once per MuJoCo version + source hash) and load the native C IK kernel."""
    global _LIB_HANDLE, _LIB_FAILED
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE
    if _LIB_FAILED:
        return None
    with _BUILD_LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE
        if _LIB_FAILED:
            return None
        try:
            mj_dir = Path(mujoco.__file__).resolve().parent
            inc_dir = mj_dir / "include"
            libs = sorted(mj_dir.glob("libmujoco.so*"))
            if not inc_dir.is_dir() or not libs:
                _LIB_FAILED = True
                return None
            key = hashlib.sha256(f"{mujoco.__version__}:{_C_SOURCE}".encode("utf-8")).hexdigest()[:16]
            cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "yam_fast_ik"
            cache_dir.mkdir(parents=True, exist_ok=True)
            so_path = cache_dir / f"fast_tool_ik_{key}.so"
            if not so_path.is_file():
                with tempfile.NamedTemporaryFile("w", suffix=".c", dir=cache_dir, delete=False) as src_file:
                    src_file.write(_C_SOURCE)
                    src_path = Path(src_file.name)
                tmp_so = cache_dir / f"fast_tool_ik_{key}.{os.getpid()}.so"
                try:
                    subprocess.run(
                        [
                            "gcc",
                            "-O3",
                            "-shared",
                            "-fPIC",
                            f"-I{inc_dir}",
                            str(src_path),
                            str(libs[0]),
                            f"-Wl,-rpath,{mj_dir}",
                            "-lm",
                            "-o",
                            str(tmp_so),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    tmp_so.replace(so_path)
                finally:
                    src_path.unlink(missing_ok=True)
                    tmp_so.unlink(missing_ok=True)

            lib = ctypes.CDLL(str(so_path))
            fn = lib.solve_pose_chunk_c
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(_IkParams),
                ctypes.c_int,
                np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
                ctypes.c_int,
                np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
                ctypes.POINTER(ctypes.c_int),
            ]
            fn.restype = ctypes.c_int
            _LIB_HANDLE = lib
            return _LIB_HANDLE
        except Exception:
            _LIB_FAILED = True
            return None


def solve_pose_sequence_fast(
    adapter,
    data,
    target_positions: np.ndarray,
    target_rotations: np.ndarray,
    initial_joints: np.ndarray,
    *,
    from_measured: bool = True,
):
    """Solve ``(N, 3)`` positions + ``(N, 3, 3)`` rotations sequentially in C, falling back per-row to
    ``adapter._solve`` only when scipy ``least_squares`` is needed."""
    from tool_pose_actions import UnreachableToolPose

    lib = load_fast_ik_lib()
    if lib is None:
        return None

    n_rows = len(target_positions)
    pos_c = np.ascontiguousarray(target_positions, dtype=np.float64).reshape(n_rows, 3)
    rot_c = np.ascontiguousarray(target_rotations, dtype=np.float64).reshape(n_rows, 9)
    out_q = np.empty((n_rows, 6), dtype=np.float64)

    params = _IkParams()
    params.base_id = int(adapter.base)
    params.tool_id = int(adapter.tool)
    for j in range(6):
        params.qpos_adr[j] = int(adapter.qpos[j])
        params.dof_adr[j] = int(adapter.dof[j])
        params.global_lower[j] = float(adapter.lower[j])
        params.global_upper[j] = float(adapter.upper[j])
    params.max_step = float(adapter.max_step)
    params.first_row_max_step = (
        float(adapter.first_row_max_step_rad) if adapter.first_row_max_step_rad is not None else -1.0
    )
    params.position_tolerance = float(adapter.position_tolerance)
    params.rotation_tolerance = float(adapter.rotation_tolerance)
    params.accept_norm = float(adapter.accept_norm)
    params.sub_stop_accept_norm = (
        float(adapter.sub_stop_accept_norm) if adapter.sub_stop_accept_norm is not None else -1.0
    )
    params.gimbal_cos_threshold = float(adapter.gimbal_cos_threshold)
    params.gimbal_lever_threshold = float(adapter.gimbal_lever_threshold)
    params.gimbal_stiffness_m = float(adapter.gimbal_stiffness_m)
    params.gimbal_pitch_floor = float(adapter.gimbal_pitch_floor)
    params.step_regularization = float(adapter.step_regularization)

    mount = getattr(adapter, "working_mount", None)
    if mount is not None:
        params.has_working_mount = 1
        m_arr = np.asarray(mount, dtype=np.float64)
        for k in range(3):
            params.working_mount[k] = float(m_arr[k])
    else:
        params.has_working_mount = 0

    frame_rot = adapter._frame_rotation()
    if frame_rot is not None:
        params.has_frame_transform = 1
        fr = np.asarray(frame_rot, dtype=np.float64).reshape(9)
        for k in range(9):
            params.frame_rotation[k] = float(fr[k])
        ft = np.asarray(getattr(adapter, "_base_translation", np.zeros(3)), dtype=np.float64)
        for k in range(3):
            params.frame_translation[k] = float(ft[k])
    else:
        params.has_frame_transform = 0

    cursor = 0
    cur_q = np.ascontiguousarray(initial_joints[:6], dtype=np.float64)
    status = ctypes.c_int(0)

    while cursor < n_rows:
        use_first = 1 if (cursor == 0 and from_measured and adapter.first_row_max_step_rad) else 0
        sub_n = n_rows - cursor
        sub_out = np.empty((sub_n, 6), dtype=np.float64)
        solved_c = lib.solve_pose_chunk_c(
            int(adapter.model._address),
            int(data._address),
            ctypes.byref(params),
            sub_n,
            pos_c[cursor:],
            rot_c[cursor:],
            cur_q,
            use_first,
            sub_out,
            ctypes.byref(status),
        )
        if solved_c > 0:
            out_q[cursor : cursor + solved_c] = sub_out[:solved_c]
            cur_q = np.ascontiguousarray(sub_out[solved_c - 1], dtype=np.float64)
            cursor += solved_c
        if cursor >= n_rows:
            break
        # Delegate the single non-LM / boundary row `cursor` to Python `_solve` (which runs scipy least_squares
        # or raises UnreachableToolPose with exact row index semantics).
        max_s = (
            max(adapter.max_step, adapter.first_row_max_step_rad)
            if (cursor == 0 and from_measured and adapter.first_row_max_step_rad)
            else None
        )
        try:
            q_row = adapter._solve(
                data, pos_c[cursor], rot_c[cursor].reshape(3, 3), cur_q, max_step=max_s
            )
        except UnreachableToolPose as error:
            if cursor > 0:
                return out_q[:cursor]
            raise UnreachableToolPose(f"Tool action row {cursor}: {error}") from error
        out_q[cursor] = q_row
        cur_q = np.ascontiguousarray(q_row, dtype=np.float64)
        cursor += 1

    return out_q
