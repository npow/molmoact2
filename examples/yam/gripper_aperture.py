"""Convert predicted YAM gripper apertures to commands in [0, 1]."""

import numpy as np

# Models whose output head is bounded strictly near [0, 1] (e.g. sigmoid / quantized) rather than an
# unconstrained continuous diffusion/flow/autoregressive linear projection. Every other continuous [0, 1]
# policy belongs to the diffusion/flow overshoot class and clips finite overshoot to [0, 1] automatically
# instead of requiring per-model allowlist edits.
_STRICT_BOUNDS = {
    "gr00t": (-0.05, 1.05),
}

# Checkpoints whose gripper head predicts the stalled follower encoder aperture (object width in ~[0.16, 0.48] on
# hardware, up to ~0.55 on 52 mm sim cylinders) rather than a teleop leader squeeze command (~0.0). Below ``knee``
# (0.62) commands ramp smoothly down to 0.0 at ``close_below`` (0.48) to drive full closing speed and 50 N PD clamping
# torque through lift and carry, while keeping ``g >= knee`` exact so pre-grasp descent never slams shut early.
STATE_GRIPPER_OVERDRIVE = {
    "dw05": (0.48, 0.62),
}
_STALLED_APERTURE_BOUNDS = (0.48, 0.62)


def clip_predicted_aperture(gripper, model_label, *, tolerance=None):
    if not np.isfinite(gripper).all():
        raise ValueError(f"{model_label} returned a non-finite gripper target")
    label = (model_label or "").lower()
    if tolerance is not None:
        lower, upper = -tolerance, 1.0 + tolerance
    elif label in _STRICT_BOUNDS:
        lower, upper = _STRICT_BOUNDS[label]
    else:
        return np.clip(gripper, 0, 1)
    if np.any((gripper < lower) | (gripper > upper)):
        raise ValueError(
            f"{model_label} returned gripper targets ranging from {gripper.min():.4f} to "
            f"{gripper.max():.4f}, outside the accepted aperture range [{lower:.2f}, {upper:.2f}]"
        )
    return np.clip(gripper, 0, 1)


def command_gripper_aperture(gripper, model_label, *, target_kind=None):
    """Map a clipped [0, 1] policy gripper prediction to a motor aperture command in [0, 1]."""
    if target_kind == "stalled_aperture":
        bounds = _STALLED_APERTURE_BOUNDS
    elif target_kind == "command":
        bounds = None
    else:
        bounds = STATE_GRIPPER_OVERDRIVE.get((model_label or "").lower())
    if bounds is None:
        return gripper
    arr = np.asarray(gripper)
    close_below, knee = bounds
    ramp = knee * np.clip((arr - close_below) / (knee - close_below), 0.0, 1.0)
    out = np.where(arr >= knee, arr, ramp)
    if np.isscalar(gripper) or arr.ndim == 0:
        return float(out)
    return out.astype(arr.dtype, copy=False)
