"""Convert predicted YAM gripper apertures to commands in [0, 1]."""
import numpy as np


# Models whose output head is bounded strictly near [0, 1] (e.g. sigmoid / quantized) rather than an
# unconstrained continuous diffusion/flow/autoregressive linear projection. Every other continuous [0, 1]
# policy belongs to the diffusion/flow overshoot class and clips finite overshoot to [0, 1] automatically
# instead of requiring per-model allowlist edits.
_STRICT_BOUNDS = {
    "gr00t": (-0.05, 1.05),
}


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
