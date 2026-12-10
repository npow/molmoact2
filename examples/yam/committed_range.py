"""Committed rows a GR00T Worker is conditioned on.

The Holesaw GR00T checkpoint normalizes the gripper within about [0, 0.96]. A Worker without the platform
clamp (PR #2661) rejects committed gripper rows outside it, and the YAM rollout commits 1.0 for a fully open
gripper. The Worker is conditioned on the clamped rows; the chunk handed back to the robot keeps the rows the
robot executes.
"""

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
