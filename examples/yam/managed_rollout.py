import argparse
import csv
from contextlib import ExitStack, nullcontext
from datetime import datetime
import json
import math
import runpy
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from chunk_fusion import MODES as CHUNK_FUSION_MODES
from committed_range import gr00t_conditioning_prefix
from gripper_aperture import clip_predicted_aperture
from rollout_compare import record_settings
import run_recording
from orchestral import Orchestral
from orchestral.core.tailnet import ManagedTailnetNode, TailscaleCli

DEFAULT_DEPLOYMENT = "steady-ape-3roj"
LEFT_CONFIG = "examples/yam/configs/pi05_holesaw_conveyor_left.yaml"
RIGHT_CONFIG = "examples/yam/configs/yam_deployment_right.yaml"
# Isaac 0.5 YAM checkpoints keep the release's bimanual layout: left arm in channels 0-6,
# right arm in 7-13. The Holesaw fine-tune saw the parked right arm as this constant
# (joints 0, gripper open), so the rollout sends exactly it and uses only the left columns.
ISAAC_PARKED_RIGHT_ARM = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
ISAAC_BIMANUAL_CONTROL_HZ = 30  # the release checkpoint's rate; one action per 30 Hz step
ISAAC_BIMANUAL_PLAN_ROWS = 20   # replan every 0.67 s instead of running the full 2 s chunk
# Committed actions (RTC) are on for every family except these. TEMPORARY EXCEPTION: their Orchestral
# plugins do not support committed actions yet, so they default to off and opt in with
# --committed-actions. Remove a family from this set when its plugin supports them.
COMMITTED_ACTIONS_DEFAULT_OFF = frozenset({"rho", "dreamzero"})
# Families fine-tuned on the Holesaw task. None has a noise-seed path.
HOLESAW_INSTRUCTION = "Pick up the hole saws from the moving conveyor belt and place them in the red case"
# A declared deployment runs the rig's Holesaw task too.
HOLESAW_FINE_TUNED_FAMILIES = frozenset({"rho", "dreamzero", "fastwam", "dw05", "aw0", "declared"})
# Checkpoints trained at 30 Hz; every other family defaults to 15 Hz.
CONTROL_HZ_30_FAMILIES = frozenset({"flux3-action", "longwam", "rho", "aw0"})
# AW-0 keeps the RoboTwin two-arm layout: our arm is in dims 0..6 and the other arm is the constant
# the checkpoint was trained with. Only the left seven action columns ever reach the robot.
PARKED_RIGHT_ARM_FAMILIES = frozenset({"isaac05", "aw0"})
# Policy-class conveyor horizon law: instead of per-model magic numbers, cap open-loop execution by physical
# belt time (~0.80 s = 12 rows at 15 Hz, ~0.67 s = 20 rows at 30 Hz, and ~0.80 s = 24 rows for unconditioned
# 30 Hz tool-pose policies so P >= 2*L + 6 gives a ~0.50 s replan interval after 5 stale + 9 lead ticks without
# phase-inverted 133 ms replanning or chopping belt jaw closures at row 13).
TOOL_POSE_FAMILIES = frozenset({"praxis1", "verne", "rho"})
# Checkpoints trained on full-FoV 4:3 frames letterboxed (resize_with_padding) to square rather than stretched.
LETTERBOX_CAMERA_FAMILIES = frozenset({"rho"})


def conveyor_plan_rows(family, control_hz, horizon, *, praxis_cold_start=False, bimanual_isaac=False):
    if family == "verne":
        return min(4, horizon)
    if family == "gr00t":
        return min(6, horizon)
    if praxis_cold_start:
        return min(PRAXIS_COLD_START_ROWS, horizon)
    if bimanual_isaac and family == "isaac05":
        return min(ISAAC_BIMANUAL_PLAN_ROWS, horizon)
    if family == "praxis1":
        return horizon
    if family in TOOL_POSE_FAMILIES and control_hz >= 25:
        return min(max(6, round(0.80 * control_hz)), horizon)
    window_s = 0.67 if control_hz >= 25 else 0.80
    return min(max(4, round(window_s * control_hz)), horizon)


DEFAULT_PLAN_ROWS = {
    "verne": 4, "gr00t": 6, "dw05": 12, "molmoact2": 12, "fastwam": 12, "dreamzero": 12, "dexmal": 12,
    "rho": 24, "aw0": 20, "longwam": 20, "flux3-action": 20,
}
# How successive chunks are joined when --chunk-fusion is not given. `splice` waits for the queued rows to run out, so a chunk
# that arrives after ~72 ms sat ~212 ms before use (observation-to-command 288 ms for DW05 on the robot); `crossfade` takes it
# on arrival (140 ms). Committed actions need splice, so they always use it.
CHUNK_FUSION_DEFAULTS = {"dw05": "crossfade", "rho": "crossfade"}
# A fused mode lets the newest chunk replace the queued gripper plan at once, and on the robot that released the gripper early
# (each chunk's gripper transition time jitters, so the first chunk that lands early fires it). Holding 4 slots at 15 Hz (dw05)
# and 6 slots at 30 Hz (rho, 200 ms) against opening prevents jittered early release / mid-pinch abort while letting jaw closure
# take effect immediately on arrival.
HOLD_GRIPPER_ROWS = {"dw05": 4, "rho": 6}
PRAXIS_MAX_OBSERVED_ROWS = 19
PRAXIS_COLD_START_ROWS = 21


def default_chunk_fusion(family, committed):
    return "splice" if committed else CHUNK_FUSION_DEFAULTS.get(family, "splice")
NOISE_SEED_FAMILIES = frozenset({"pi05", "flux3-action", "longwam", "praxis1"})
# The rig's arm swap belongs to this checkpoint, not to every bimanual Praxis model.
PRAXIS_HOLESAW_BIMANUAL_CHECKPOINT = (
    "file:///cache/private-checkpoints/praxis1-yam-holesaw-15hz-full-step001155"
)
# Bimanual Holesaw fine-tune from orchestral/models/praxis1/finetune.py: working arm in the left slot (0..12) in its
# own base frame at grasp_site, unswapped cameras, and the dataset's base-frame parked right arm constant in 13..25.
PRAXIS_HOLESAW_RECIPE_BIMANUAL_REPO = "hf://orchestrallabs/praxis1-yam-holesaw-conveyor-lora"
# The single-arm Holesaw checkpoint: the working arm's pose at grasp_site in its own base frame.
PRAXIS_HOLESAW_SINGLE_ARM_REPO = "hf://orchestrallabs/praxis-1-holesaw-single-arm"


def praxis_holesaw_bimanual(checkpoint_uri):
    return (checkpoint_uri or "") == PRAXIS_HOLESAW_BIMANUAL_CHECKPOINT


def praxis_holesaw_recipe_bimanual(checkpoint_uri):
    return (checkpoint_uri or "").split("@", 1)[0] == PRAXIS_HOLESAW_RECIPE_BIMANUAL_REPO


def praxis_holesaw_single_arm(checkpoint_uri):
    return (checkpoint_uri or "").split("@", 1)[0] == PRAXIS_HOLESAW_SINGLE_ARM_REPO


FLUX_EE50_SEMANTICS_FILE = Path(__file__).with_name("configs") / "flux3_ee50_semantics.json"
VERNE_30HZ_SEMANTICS_FILE = Path(__file__).with_name("configs") / "verne_holesaw_semantics.json"
DEXMAL_LEGACY_PI_MARKERS = (
    "orchestrallabs/dexmal-dw05-yam-holesaw-two-camera",
    "dm05-holesaw-step002000",
)


def _ee50_checkpoint(deployment):
    ref = ((getattr(deployment, "checkpoint_uri", "") or "") + " " + (getattr(deployment, "model_id", "") or "")).lower()
    return "ee50" in ref


def _verne_30hz_checkpoint(deployment):
    ref = ((getattr(deployment, "checkpoint_uri", "") or "") + " " + (getattr(deployment, "model_id", "") or "")).lower()
    return "verne" in ref and "30hz" in ref


def dexmal_legacy_pi_joint1(checkpoint_uri, model_id=""):
    """True for Nov-21 Holesaw v1 Dexmal checkpoints trained before the left YAM waist was re-homed by -pi."""
    ref = ((checkpoint_uri or "") + " " + (model_id or "")).lower()
    return any(marker in ref for marker in DEXMAL_LEGACY_PI_MARKERS)

original_init = ManagedTailnetNode.__init__
original_run = TailscaleCli.run

def initialize_node(self, *args, **kwargs):
    kwargs["join_timeout_s"] = 120.0
    original_init(self, *args, **kwargs)

def run_tailscale(self, *args, timeout=10.0):
    if args and args[0] == "up":
        timeout = 90.0
    return original_run(self, *args, timeout=timeout)

ManagedTailnetNode.__init__ = initialize_node
TailscaleCli.run = run_tailscale

# (model ID prefix, family). Longer prefixes come before shorter ones ("flux3-action" before "flux3").
FAMILY_PREFIXES = (("pi05", "pi05"), ("holesaw-api", "pi05"), ("gr00t", "gr00t"),
                   ("molmoact2", "molmoact2"), ("dm05", "dexmal"), ("dexmal", "dexmal"),
                   ("praxis1", "praxis1"), ("praxis-1", "praxis1"), ("verne", "verne"), ("isaac05", "isaac05"),
                   ("flux3-action", "flux3-action"), ("flux3", "flux3-action"),
                   ("longwam", "longwam"), ("long-wam", "longwam"),
                   ("rho", "rho"), ("dreamzero", "dreamzero"), ("fastwam", "fastwam"),
                   ("dw05", "dw05"), ("aw0", "aw0"))


def policy_family(model_id):
    """Select a YAM action adapter using the registered model ID."""
    name = model_id.lower()
    for prefix, family in FAMILY_PREFIXES:
        if name == prefix or name.startswith(prefix + "-"):
            return family
    return None


#: The family of a deployment whose own declaration (Orchestral io_spec.semantics) says its values are tool
#: poses; it needs no entry in the family tables. The YAM arm's joints, as the declared kinematics name them.
DECLARED_FAMILY = "declared"
YAM_JOINTS = [f"joint{i}" for i in range(1, 7)]
#: Cell-level joint and forward-sector bounds for the left YAM arm on the bimanual Holesaw conveyor rig:
#: keeps both the wrist/gripper (+joint1) and 24.4 cm rear elbow boom (-joint1) >= 13 cm clear of the
#: overhead camera mast at (x ~ 0.00, y ~ +0.22) and prevents crossing behind the x = 0 shoulder singularity.
HOLESAW_LEFT_JOINT_BOUNDS = {"joint1": (-0.80, 0.72)}
HOLESAW_LEFT_WORKSPACE_BOUNDS = {
    "azimuth_bounds": (-0.75, 0.68),
    "min_x_ramp": ((0.18, 0.044), (0.28, 0.130)),
    "max_z": 0.44,
}


def holesaw_declared_poses(semantics, identity):
    """Build ``DeclaredToolPoses`` configured for smooth, pole-safe left-arm execution on the Holesaw rig."""
    from declared_tool_poses import DeclaredToolPoses
    from tool_pose_actions import ConveyorToolPoseMixin

    return DeclaredToolPoses(
        semantics,
        state_dim=identity["state_dim"],
        action_shape=(identity["action_horizon"], identity["action_dim"]),
        descriptions=[Path(__file__).with_name("configs")],
        group=semantics.get("group", "single"),
        joint_names=YAM_JOINTS,
        # 0.16 rad per 30 Hz row (4.8 rad/s) tracks fast wrist unfolds without 7.5 rad/s null-space whips.
        # At the home mechanical stop (joint2 = 0 on the follower), the GELLO leader arm in the Holesaw demos
        # rests down to joint2 = -0.37 rad (~21 mm below the follower's -0.05 rad bound); accept_norm=10 and
        # sub_stop_accept_norm=12 let sub-stop poses project cleanly onto joint2 = -0.05 rad while interior
        # poses solve to sub-mm accuracy. Shares ConveyorToolPoseMixin's SE(3) Nyquist filter + 200 ms belt
        # grasp-trough dwell so all declared tool-pose conveyor policies (FLUX EE-50, Verne 30 Hz) inherit it.
        max_joint_step_rad=ConveyorToolPoseMixin.step_floor_rad,
        first_row_max_step_rad=ConveyorToolPoseMixin.first_row_max_step_rad,
        joint_limit_margin_rad=0.05,
        accept_norm=10.0,
        sub_stop_accept_norm=12.0,
        rotation_tolerance=0.04,
        step_regularization=ConveyorToolPoseMixin.step_regularization,
        pose_smooth_passes=ConveyorToolPoseMixin.pose_smooth_passes,
        joint_smooth_passes=ConveyorToolPoseMixin.joint_smooth_passes,
        grasp_close_dwell_s=ConveyorToolPoseMixin.grasp_close_dwell_s,
        joint_bounds=HOLESAW_LEFT_JOINT_BOUNDS,
        workspace_bounds=HOLESAW_LEFT_WORKSPACE_BOUNDS,
    )


def declared_semantics(client, deployment, path=None):
    """What the deployment's values mean: a local declaration file if given (logged), else its checkpoint's own.

    The control plane inspects the deployment's checkpoint (its URI and options) and returns its io_spec with the
    declared semantics; a checkpoint without one returns None, and the rollout falls back to the family tables.
    """
    if path is not None:
        print(f"[semantics] Using the local declaration {path} instead of the deployment's.", flush=True)
        return json.loads(Path(path).read_text())
    if not getattr(deployment, "checkpoint_uri", ""):
        return None
    options = (getattr(deployment, "data", None) or {}).get("checkpoint_options") or {}
    reply = client._http.post("/v1alpha1/checkpoints:inspect", timeout=180, json={
        "checkpointUri": deployment.checkpoint_uri, "checkpointOptions": {k: str(v) for k, v in options.items()}})
    if getattr(reply, "status_code", 200) in (400, 404):
        # (404: a private family the caller cannot inspect.) The deployment's own options do not describe its checkpoint (an imported Model keeps them on the
        # Model record), so the control plane cannot inspect it from here: fall back to the bundled EE-50 declaration if matching, else the family tables.
        message = (reply.json() if reply.headers.get("content-type", "").startswith("application/json")
                   else {}).get("message") or reply.text
        if _ee50_checkpoint(deployment) and FLUX_EE50_SEMANTICS_FILE.is_file():
            print(f"[semantics] Control-plane inspect returned {reply.status_code} ({message}) for "
                  f"{deployment.checkpoint_uri}; using {FLUX_EE50_SEMANTICS_FILE}.", flush=True)
            return json.loads(FLUX_EE50_SEMANTICS_FILE.read_text())
        if _verne_30hz_checkpoint(deployment) and VERNE_30HZ_SEMANTICS_FILE.is_file():
            print(f"[semantics] Control-plane inspect returned {reply.status_code} ({message}) for "
                  f"{deployment.checkpoint_uri}; using {VERNE_30HZ_SEMANTICS_FILE}.", flush=True)
            return json.loads(VERNE_30HZ_SEMANTICS_FILE.read_text())
        print(f"[semantics] Cannot inspect {deployment.checkpoint_uri} ({message}); "
              "using the family tables.", flush=True)
        return None
    reply.raise_for_status()
    semantics = (reply.json().get("ioSpec") or {}).get("semantics")
    if semantics is None and _ee50_checkpoint(deployment) and FLUX_EE50_SEMANTICS_FILE.is_file():
        print(f"[semantics] Using {FLUX_EE50_SEMANTICS_FILE} for {deployment.checkpoint_uri}.", flush=True)
        return json.loads(FLUX_EE50_SEMANTICS_FILE.read_text())
    if semantics is None and _verne_30hz_checkpoint(deployment) and VERNE_30HZ_SEMANTICS_FILE.is_file():
        print(f"[semantics] Using {VERNE_30HZ_SEMANTICS_FILE} for {deployment.checkpoint_uri}.", flush=True)
        return json.loads(VERNE_30HZ_SEMANTICS_FILE.read_text())
    return semantics


def declares_tool_poses(semantics):
    return isinstance(semantics, dict) and any(
        segment.get("kind") in ("tool_position", "tool_rotation") for segment in semantics.get("action", ()))


def parse_camera_map(text):
    """``input=role,...``: which rig camera (top, left, right) feeds each of the deployment's image inputs."""
    pairs = [item.split("=", 1) for item in text.split(",") if item]
    if any(len(pair) != 2 for pair in pairs):
        raise argparse.ArgumentTypeError("use input=role pairs, e.g. images.wrist=left,images.left=top")
    return {name.strip(): role.strip() for name, role in pairs}


def placeholder_state(family, dimension):
    if family == "praxis1":
        if dimension == 16:
            from tool_pose_actions import HolesawBimanualActions

            return np.r_[HolesawBimanualActions.parked_state,
                         np.array([0.7, -0.23, 0.38, 1, 0, 0, 0, 0.5], dtype=np.float32)]
        return np.array([0.3, 0, 0.3, 1, 0, 0, 0, 0.5], dtype=np.float32)
    if family == "verne":
        return np.array([0.3, 0, 0.3, 0, 0, 0, 0.5], dtype=np.float32)
    if family == "rho":
        return np.array([0.3, 0, 0.3, 0, 0, 0, 1, 0.5], dtype=np.float32)
    state = np.zeros(dimension, dtype=np.float32)
    state[0], state[6] = np.pi, 0.5
    if dimension == 14:
        state[13] = 0.5
        if family == "aw0":
            state[7:] = ISAAC_PARKED_RIGHT_ARM
    return state


def committed_contract(family, identity):
    """What a Worker must accept as ``committed_actions`` for this family, for the refusal message."""
    width, horizon = identity["action_dim"], identity["action_horizon"]
    space = {
        "rho": "absolute end-effector rows [x y z qx qy qz qw gripper] in the rho_tool frame (the commands the "
               "arm will run, as forward kinematics), gripper 1 = open",
        "aw0": "absolute 14-value joint rows: this arm in 0..6 and the parked right arm [0,0,0,0,0,0,1] in 7..13",
        "praxis1": "absolute tool-pose rows in the layout the Worker returns",
        "verne": "absolute tool-pose rows in the layout the Worker returns",
        "declared": "rows in the layout its semantics declare (for tool poses, the queued commands as forward "
                    "kinematics of the declared tool frame)",
    }.get(family, "absolute rows in the same space and width as the returned actions")
    return (f"a committed_actions input of shape (k, {width}), 1 <= k < {horizon}, holding {space}, "
            f"and a returned chunk whose first k rows equal it exactly")


def require_committed_actions(host, family):
    """Committed actions (RTC) are mandatory: a Worker without them is refused before any motion."""
    if not host.supports_committed_actions():
        model = host.identity.get("model_ref") or family
        raise SystemExit(
            f"The {family} Worker ({model}) does not support committed actions, which every Worker must. "
            f"Its plugin must implement {committed_contract(family, host.identity)}."
        )


def committed_enabled(family, args):
    """Committed actions are on unless the family is a temporary exception and the user did not opt in.

    A declared deployment always uses them (set once the session is open)."""
    if family == DECLARED_FAMILY:
        return bool(getattr(args, "committed_actions", False))
    if getattr(args, "no_committed_actions", False):
        return False
    # Praxis-1's worker does not condition session.step(obs) on committed_actions; it applies post-hoc
    # rtc.rebase_into_prefix + grip_crossfade, which overwrites rows 0..8 where Holesaw Praxis checkpoints
    # place their 0.90-1.00 red-case release pulse (crushing drop aperture to 0.14-0.28). Default off for them.
    if (
        (
            getattr(args, "praxis_holesaw_single_arm", False)
            or getattr(args, "praxis_holesaw_recipe_bimanual", False)
            or getattr(args, "dexmal_holesaw", False)
            or getattr(args, "dw05_holesaw", False)
        )
        and not getattr(args, "committed_actions", False)
    ):
        return False
    return family not in COMMITTED_ACTIONS_DEFAULT_OFF or bool(getattr(args, "committed_actions", False))


def probe(host, family, instruction, *, committed_actions=True, noise_seed=None, state=None):
    if committed_actions:
        require_committed_actions(host, family)
    if family == "pi05":
        if noise_seed is None:
            print("Staging pi0.5 session opened and RTC support confirmed.")
            return
    if family == "longwam" and not getattr(host.session, "supports_observe", False):
        raise SystemExit("Long-WAM requires a Worker and SDK that support observation-only requests.")

    state = placeholder_state(family, host.identity["state_dim"]) if state is None else state
    camera_mapping = host.identity["camera_mapping"]
    spec = host.session.grant.io_spec
    cameras = {name: np.zeros((*shape, 3), np.uint8) for name, shape in spec.cameras.items()}
    inputs = {"state": state}
    if "history_rows" in host.identity:
        from temporal_joint_history import TemporalJointHistory

        history = TemporalJointHistory(host.identity["history_rows"])
        history.observe(cameras, state)
        cameras, inputs = history.inputs()
    elif family in PARKED_RIGHT_ARM_FAMILIES and len(state) == 14:
        state[7:] = ISAAC_PARKED_RIGHT_ARM

    predict = dict(cameras=cameras, instruction=instruction, **inputs)
    noise = {} if noise_seed is None else {"noise_seed": noise_seed}
    actions = np.asarray(host.session.predict(**predict, **noise, episode_start=True).actions, dtype=np.float32)
    expected = (host.identity["action_horizon"], host.identity["action_dim"])
    if actions.shape != expected or not np.isfinite(actions).all():
        raise SystemExit(f"{family} did not return a finite action chunk of shape {expected}.")
    if family == "flux3-action":
        clip_predicted_aperture(actions[:, 6], family)
    if family == "longwam":
        host.session.observe(**predict)
    if not committed_actions:
        host.begin_episode()
        print(f"Staging {family} returned a finite {expected[0]} × {expected[1]} action chunk "
              f"using {', '.join(camera_mapping.values())}.", flush=True)
        return
    prefix = actions[:1].copy()
    if family in {"rho", "verne"}:  # pose rows end with the gripper (praxis1's inverted one is left as is)
        prefix[:, -1] = np.clip(prefix[:, -1], 0, 1)
    elif family == "gr00t":
        prefix = gr00t_conditioning_prefix(prefix)
    elif family != "praxis1":
        prefix[:, 6] = np.clip(prefix[:, 6], 0, 1)
    if family in PARKED_RIGHT_ARM_FAMILIES and expected[1] == 14:
        prefix[:, 7:] = ISAAC_PARKED_RIGHT_ARM
    continued = np.asarray(
        host.session.predict(**predict, **noise, committed_actions=prefix).actions, dtype=np.float32,
    )
    if continued.shape != expected or not np.isfinite(continued).all() or not np.array_equal(continued[:1], prefix):
        raise SystemExit(f"{family} did not return a finite chunk preserving the committed action.")
    if family == "flux3-action":
        clip_predicted_aperture(continued[:, 6], family)
    host.begin_episode()
    status = " and preserved a committed row"
    print(f"Staging {family} returned a finite {expected[0]} × {expected[1]} action chunk "
          f"using {', '.join(camera_mapping.values())}{status}.", flush=True)


def rollout_joint_policy(host, identity, args):
    import rerun as rr
    from omegaconf import OmegaConf
    from launch_yaml_eval_molmoact import (
        _build_env,
        resolve_bimanual_execution_mask,
        validate_bimanual_model_arm_order,
    )

    rollout = runpy.run_path(str(Path(__file__).with_name("rollout_loop.py")))
    family = args.policy_family
    checked_shape = (identity["action_horizon"], identity["action_dim"])
    bimanual_layout = family in PARKED_RIGHT_ARM_FAMILIES and (identity["state_dim"], checked_shape[1]) == (14, 14)
    praxis_bimanual = family == "praxis1" and identity["state_dim"] == 16
    declared = getattr(args, "declared", None)  # DeclaredToolPoses when the deployment declares tool poses
    state_width, action_width = {"praxis1": (16, 26) if praxis_bimanual else (8, 13), "verne": (7, 10), "rho": (8, 8),
                                         "aw0": (14, 14)}.get(
        family, (14, 14) if bimanual_layout else (7, 7))
    if declared is not None:  # the declaration was checked against these shapes when it was read
        state_width, action_width = identity["state_dim"], checked_shape[1]
    if identity["state_dim"] != state_width or checked_shape[1] != action_width or checked_shape[0] <= 0:
        raise SystemExit(f"Unexpected {family} contract for YAM: {checked_shape}")
    if args.control_hz is None and declared is not None:
        args.control_hz = declared.control_rate_hz
    if args.control_hz is None:
        args.control_hz = (ISAAC_BIMANUAL_CONTROL_HZ if bimanual_layout and family == "isaac05"
                           else 30 if family in CONTROL_HZ_30_FAMILIES else 15)
    praxis_holesaw_ft = bool(
        getattr(args, "praxis_holesaw_single_arm", False) or getattr(args, "praxis_holesaw_recipe_bimanual", False)
    )
    committed = committed_enabled(family, args)
    if getattr(args, "fusion_rows", None) is None:
        args.fusion_rows = (
            6 if (family == DECLARED_FAMILY and not committed)
            else 5 if (praxis_holesaw_ft and not committed)
            else max(3, round(0.20 * args.control_hz)) if not committed
            else 4
        )
    if args.chunk_fusion is None:
        args.chunk_fusion = (
            "crossfade"
            if not committed and (
                family == DECLARED_FAMILY
                or praxis_holesaw_ft
                or getattr(args, "dexmal_holesaw", False)
                or getattr(args, "dw05_holesaw", False)
                or family in CHUNK_FUSION_DEFAULTS
                or getattr(args, "no_committed_actions", False)
            )
            else default_chunk_fusion(family, committed)
        )
    plan_rows = getattr(args, "plan_rows", None) or (
        (
            checked_shape[0]
            if args.chunk_fusion == "splice"
            else min(checked_shape[0], max(6, round(0.93 * args.control_hz)))
        )
        if declared is not None
        else conveyor_plan_rows(
            family,
            args.control_hz,
            checked_shape[0],
            praxis_cold_start=praxis_holesaw_ft,
            bimanual_isaac=bimanual_layout,
        )
    )
    if plan_rows > checked_shape[0]:
        raise SystemExit(f"--plan-rows must not exceed the chunk length ({checked_shape[0]})")
    lead_steps = args.prefetch_lead_steps
    if lead_steps is None:
        default_lead = {
            "verne": 1, "gr00t": 2, "flux3-action": 4, "longwam": 6, "rho": 9, "aw0": 7,
            "dw05": 4 if not committed else 3, "praxis1": 6, "molmoact2": 3, "fastwam": 3,
            "dreamzero": 4, "dexmal": 3,
        }.get(family, max(3, round(0.25 * args.control_hz)))
        if family == "flux3-action" and "history_rows" in identity and committed:
            # 42x7 8-frame temporal Flux3 joint checkpoints take ~190 ms p50 on 1x B200 (~5.8 ticks at 30 Hz);
            # lead=7 (233 ms, well inside rtc_max_prefix=16) avoids missing 30 Hz chunk boundaries.
            default_lead = 7
        if declared is not None:
            # Spliced/committed runs queue ~0.6 s of rows; fusing runs (crossfade) blend immediately on arrival
            # (~180 ms on cfg=1 up to ~370 ms p95 with CFG + 30 Hz IK), so a 0.5 s lead (15 ticks at 30 Hz, with
            # 28 plan_rows >= 2*L + 2) avoids missing boundaries while adding zero extra latency on fast workers.
            lead_sec = 0.5 if args.chunk_fusion != "splice" else 0.6
            default_lead = math.ceil(lead_sec * args.control_hz)
        lead_steps = min(default_lead, plan_rows - 1)
    if lead_steps >= plan_rows:
        raise SystemExit(f"--prefetch-lead-steps must be below the rollout plan length ({plan_rows})")
    if committed and (args.chunk_fusion != "splice" or lead_steps < 1):
        raise SystemExit("Committed actions are on: use --chunk-fusion splice and at least one prefetch lead step.")
    temporal_history = None
    if "history_rows" in identity:
        from temporal_joint_history import TemporalJointHistory

        temporal_history = TemporalJointHistory(identity["history_rows"])
    pose_actions = declared
    if family in TOOL_POSE_FAMILIES:
        from tool_pose_actions import (
            HolesawBimanualActions,
            HolesawRecipeBimanualActions,
            HolesawRhoActions,
            HolesawSingleArmActions,
            HolesawVerneActions,
        )

        holesaw_single_arm = family == "praxis1" and getattr(args, "praxis_holesaw_single_arm", False)
        holesaw_recipe_bimanual = family == "praxis1" and getattr(args, "praxis_holesaw_recipe_bimanual", False)
        holesaw_swapped_bimanual = praxis_bimanual and not holesaw_recipe_bimanual
        adapter = (HolesawRhoActions if family == "rho"
                   else HolesawVerneActions if family == "verne"
                   else HolesawRecipeBimanualActions if holesaw_recipe_bimanual
                   else HolesawBimanualActions if holesaw_swapped_bimanual
                   else HolesawSingleArmActions)
        pose_actions = adapter(
            model_path=Path(__file__).with_name("configs") / "yam_holesaw_kinematics.urdf",
            base_body="base",
            tool_body=("rho_tool" if family == "rho"
                       else "grasp_site" if (praxis_bimanual or holesaw_single_arm or holesaw_recipe_bimanual)
                       else "gripper"),
            joint_names=[f"joint{i}" for i in range(1, 7)],
            max_joint_step_rad=0.16 if family == "rho" else 0.12,
            control_hz=args.control_hz,
        )
    left = OmegaConf.to_container(OmegaConf.load(LEFT_CONFIG), resolve=True)
    right = OmegaConf.to_container(OmegaConf.load(RIGHT_CONFIG), resolve=True)
    validate_bimanual_model_arm_order(left, right)
    mask = resolve_bimanual_execution_mask(
        bimanual=True, active_arm_side="left",
        execution_mode="shadow" if args.shadow else "active_arm_hold",
        # Cap against live encoder feedback (target - measured), not step-to-step delta,
        # so it does not shrink with control_hz. In the Holesaw demos leader commands lead
        # the follower encoders by up to ~0.4 rad at p99 (matching first_row_max_step_rad=0.5);
        # tighter bounds starve PD torque and clip committed prefixes. Gripper stays 1.0 for grip force.
        both_arm_max_delta=([0.5] * 6 + [1.0]) * 2,
    )
    rig_cameras = {"top": "front_camera", "left": "left_camera", "right": "right_camera"}
    camera_mapping = identity["camera_mapping"]
    bindings = {name: f"{rig_cameras[role]}_rgb" for role, name in camera_mapping.items()}
    for role in rig_cameras.keys() - camera_mapping.keys():
        left["sensors"]["cameras"][rig_cameras[role]]["enabled"] = False
    input(f"{family} left-arm rollout at {args.control_hz:g} Hz. Instruction: {args.instruction!r}. "
          "Clear the workspace, then press Enter to start (Ctrl+C stops)... ")
    output_path = (
        args.rrd.expanduser().resolve() if args.rrd else
        Path("yam_eval_runs/rerun") / f"{args.deployment}_{datetime.now().astimezone():%Y%m%d_%H%M%S}.rrd"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # What rollout_compare.py groups runs by when it ranks the settings tried.
    settings = dict(
        deployment=args.deployment, family=args.policy_family, control_hz=args.control_hz,
        chunk_fusion=args.chunk_fusion, fusion_rows=args.fusion_rows,
        prefetch_lead_steps=lead_steps, committed_actions=committed,
        execution_mode="shadow" if args.shadow else "active_arm_hold",
        seconds=args.seconds, noise_seed=args.noise_seed, instruction=args.instruction, plan_rows=plan_rows)
    record_settings(output_path, settings)
    sensor_roles = {
        "top": "front_camera_rgb",
        "left": "left_camera_rgb",
        "right": "right_camera_rgb",
    }
    camera_paths = {
        sensor_role: model_camera
        for model_camera, rig_camera in bindings.items()
        for sensor_role, configured_rig_camera in sensor_roles.items()
        if rig_camera == configured_rig_camera
    }
    frame_counts = {name: 0 for name in bindings}
    count_lock = threading.Lock()
    recording_start = time.monotonic()
    recording = rr.RecordingStream(f"yam_{family}_rollout")
    print(f"[rerun] Recording every captured camera frame to {output_path}", flush=True)
    try:
        with recording:
            recording.save(output_path, default_blueprint=rollout["record_blueprint"](bindings, control_trace=True))
            recording.log(
                "/task/instruction",
                rr.TextDocument(f"# Task instruction\n\n{args.instruction}", media_type="text/markdown"),
                static=True,
            )
            with TemporaryDirectory(prefix="holesaw-rollout-") as config_dir, ExitStack() as stack:
                left_config = Path(config_dir) / "left.yaml"
                OmegaConf.save(OmegaConf.create(left), left_config)
                env, *_ = _build_env(
                    SimpleNamespace(
                        config_path=left_config, right_config_path=RIGHT_CONFIG,
                        control_hz=args.control_hz, max_steps=None,
                    ),
                    camera_frame_callback=lambda camera, frame, timestamp: (
                        run_recording.current().frame(camera, frame, captured_ns=run_recording.ns(timestamp)),
                        rollout["record_camera_frame"](
                            recording, camera_paths, frame_counts, count_lock, recording_start,
                            camera, frame, timestamp,
                        ),
                    ),
                )
                trace = None
                try:
                    predict_timeout = getattr(args, "predict_timeout", 2.5)
                    max_prediction_failures = getattr(args, "max_prediction_failures", 3)
                    joint1_offset = float(getattr(args, "joint1_offset", 0.0))
                    timestamp_observations = (declared.episode_time if declared is not None
                                              else family in {"verne", "isaac05"})
                    state_padding = ISAAC_PARKED_RIGHT_ARM if bimanual_layout else None
                    image_fit = "pad" if family in LETTERBOX_CAMERA_FAMILIES else "stretch"
                    warm_call_ms = None
                    # _build_env runs after the Enter prompt and resets can_left/can_right via netlink.
                    # Send one live-camera warmup prediction before starting the rollout clock so any
                    # idle/netlink Tailnet/DERP stall is detected and redialed before tick 0.
                    if callable(getattr(env, "get_obs", None)) and callable(getattr(host.session, "predict", None)):
                        obs = env.get_obs()
                        frames = rollout["frames_for_policy"](
                            obs, host.session.grant.io_spec.cameras, bindings, image_fit=image_fit
                        )
                        measured = mask.validate_state(obs["joint_positions"], name="policy input state")
                        history_inputs = None
                        warm_cameras = frames
                        if temporal_history is not None:
                            warm_history = TemporalJointHistory(identity["history_rows"])
                            warm_history.observe(frames, measured[:7])
                            warm_cameras, history_inputs = warm_history.inputs()
                        warmup_timeout = max(predict_timeout, 15.0)
                        for attempt in range(3):
                            try:
                                _, warm_elapsed = rollout["checked_chunk"](
                                    host.session, warm_cameras, measured[:7].copy(), args.instruction,
                                    episode_start=True, action_shape=checked_shape, model_label=family,
                                    pose_actions=pose_actions, matrix_policy=family == "praxis1",
                                    observation_time=0.0 if timestamp_observations else None,
                                    max_plan_rows=plan_rows, history_inputs=history_inputs,
                                    state_padding=state_padding, noise_seed=args.noise_seed,
                                    predict_timeout=warmup_timeout, joint1_offset=joint1_offset,
                                )
                                warm_call_ms = warm_elapsed * 1000.0
                                print(f"[{family.lower()}] Post-CAN live warmup ready in {warm_call_ms:.0f} ms.",
                                      flush=True)
                                break
                            except Exception as error:
                                if attempt == 2:
                                    raise
                                print(f"[{family.lower()}] Post-CAN warmup stalled ({type(error).__name__}: {error}); "
                                      "re-opening QUIC transport...", flush=True)
                        transport = getattr(host.session, "_transport", None)
                        if isinstance(getattr(transport, "_timeout_s", None), (int, float)):
                            transport._timeout_s = float(predict_timeout)
                        if callable(getattr(host.session, "new_episode", None)):
                            host.session.new_episode()
                    trace = rollout["RolloutTrace"](recording, recording_start, host.session)
                    stack.enter_context(run_recording.recording(
                        args, loop="managed", model=family, prompt=args.instruction, **settings)).attach(host.session)
                    try:
                        praxis_single_arm_stateless = bool(getattr(args, "praxis_holesaw_single_arm", False))
                        rollout["run"](
                            env, host.session, mask, seconds=args.seconds, instruction=args.instruction,
                            shadow=args.shadow, lead_steps=lead_steps,
                            camera_bindings=bindings, history_offsets=(), control_hz=args.control_hz,
                            action_shape=checked_shape,
                            model_label=family, pose_actions=pose_actions, matrix_policy=family == "praxis1",
                            # Isaac is conditioned on time since the episode began.
                            timestamp_observations=timestamp_observations, max_plan_rows=plan_rows,
                            temporal_history=temporal_history,
                            chunk_fusion=args.chunk_fusion, fusion_rows=args.fusion_rows,
                            hold_gripper_rows=HOLD_GRIPPER_ROWS.get(family, 0),
                            state_padding=state_padding,
                            trace=trace,
                            committed_actions=committed,
                            stream_observations=(declared.frame_stream if declared is not None
                                                 else (family in {"longwam", "praxis1"} and not praxis_single_arm_stateless)),
                            # Praxis encodes the window it is sent. With 20 or more observed frames between two predictions
                            # but fewer than a full 24, the Worker rebuilds the whole window at call time: 106-127 ms instead
                            # of 30 ms, whenever the count lands there (and on the second call of every run). 19 or fewer
                            # takes the cold-start path (about 30 ms) every time.
                            max_observed_rows=PRAXIS_MAX_OBSERVED_ROWS if family == "praxis1" else None,
                            noise_seed=args.noise_seed,
                            predict_timeout=predict_timeout,
                            max_prediction_failures=max_prediction_failures,
                            command_substeps=max(1, round(60 / args.control_hz)),
                            joint1_offset=joint1_offset,
                            initial_call_ms=warm_call_ms,
                            image_fit=image_fit,
                        )
                    except KeyboardInterrupt:
                        pass
                finally:
                    try:
                        # Release CAN motors and stop camera callbacks before flushing/uploading recordings.
                        env.close()
                    finally:
                        try:
                            if trace is not None:
                                trace.stop()
                        finally:
                            stack.close()
    finally:
        recording.disconnect()
    print(f"[rerun] Saved {', '.join(f'{name}={count}' for name, count in frame_counts.items())} frames to {output_path}",
          flush=True)


def soak_endpoint(host, identity, args):
    """Continuously query a YAM endpoint from live cameras without a robot."""
    import rerun as rr
    from omegaconf import OmegaConf
    from gello_min.v4l2_camera import V4L2Camera

    rollout = runpy.run_path(str(Path(__file__).with_name("rollout_loop.py")))
    config = OmegaConf.to_container(OmegaConf.load(LEFT_CONFIG), resolve=True)
    rig_cameras = {"top": "front_camera", "left": "left_camera", "right": "right_camera"}
    camera_mapping = identity["camera_mapping"]
    camera_configs = config["sensors"]["cameras"]
    duration = args.soak_hours * 3600.0
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    model_label = args.policy_family
    output_path = args.rrd.expanduser().resolve() if args.rrd else None
    metrics_path = (
        args.metrics.expanduser().resolve() if args.metrics else
        Path("yam_eval_runs/soak") / f"{model_label}_soak_{stamp}.metrics.csv"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = (
        output_path.with_suffix(".summary.json")
        if output_path is not None else metrics_path.with_suffix(".summary.json")
    )
    frame_counts = {name: 0 for name in camera_mapping.values()}
    count_lock = threading.Lock()
    cameras = {}
    latencies_ms = []
    server_ms = []
    session_ms = []
    outer_overhead_ms = []
    stage_values = {
        name: [] for name in (
            "encode_ms", "network_ms", "worker_decode_ms", "worker_queue_ms",
            "model_ms", "worker_overhead_ms", "client_decode_ms", "stage_sum_ms",
            "stage_residual_ms",
        )
    }
    calls = errors = camera_errors = 0
    interrupted = False
    state = placeholder_state(args.policy_family, identity["state_dim"])
    recording_start = time.monotonic()
    soak_started_at = None
    recording = rr.RecordingStream(f"yam_{model_label}_live_camera_soak") if output_path is not None else None
    print(f"[soak] {model_label} live camera input, no robot/CAN opened; fixed placeholder state, {args.soak_hours:g} h.",
          flush=True)
    if recording is None:
        print(f"[soak] RRD disabled. Metrics: {metrics_path}", flush=True)
    else:
        print(f"[soak] RRD: {output_path}\n[soak] Metrics: {metrics_path}", flush=True)
    try:
        with (recording if recording is not None else nullcontext()):
            if recording is not None:
                recording.save(
                    output_path,
                    default_blueprint=rollout["record_blueprint"](
                        {name: name for name in camera_mapping.values()}
                    ),
                )
                recording.log(
                    "/task/soak",
                    rr.TextDocument(
                        f"# {model_label} endpoint soak\n\n"
                        f"Deployment: `{args.deployment}`\n\n"
                        f"Duration: {args.soak_hours:g} hours. Live cameras; fixed placeholder robot state. "
                        "No robot or CAN interface is opened.",
                        media_type="text/markdown",
                    ),
                    static=True,
                )
            try:
                for role, model_name in camera_mapping.items():
                    camera_key = rig_cameras[role]
                    camera_config = camera_configs[camera_key]
                    if not camera_config.get("enabled", True):
                        raise RuntimeError(f"Required live camera {camera_key} is disabled in {LEFT_CONFIG}")
                    cameras[role] = V4L2Camera(
                        str(camera_config["device_id"]),
                        width=int(camera_config.get("width", 640)),
                        height=int(camera_config.get("height", 480)),
                        fps=int(camera_config.get("fps", 30)),
                        frame_callback=(
                            lambda frame, timestamp, role=role, model_name=model_name:
                                rollout["record_camera_frame"](
                                    recording, {role: model_name}, frame_counts, count_lock,
                                    recording_start, role, frame, timestamp,
                                )
                        ) if recording is not None else None,
                    )
                for role, camera in cameras.items():
                    camera.read()
                    print(f"[soak] Live {role} camera ready.", flush=True)

                started_at = time.monotonic()
                soak_started_at = started_at
                deadline = started_at + duration
                last_report = started_at
                print("[soak] Starting back-to-back predictions; Ctrl+C stops early.", flush=True)
                with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
                    writer = csv.writer(metrics_file)
                    writer.writerow((
                        "call", "elapsed_sec", "result", "client_ms", "session_total_ms",
                        "encode_ms", "network_ms", "worker_decode_ms", "worker_queue_ms",
                        "model_ms", "worker_overhead_ms", "client_decode_ms", "stage_sum_ms",
                        "stage_residual_ms", "outer_overhead_ms", "trace_id", "error",
                    ))
                    while time.monotonic() < deadline:
                        call_started = time.monotonic()
                        try:
                            images = {role: camera.read()[0] for role, camera in cameras.items()}
                            result = host.act(images, state, instruction=args.instruction, noise_seed=args.noise_seed)
                            elapsed_ms = (time.monotonic() - call_started) * 1000.0
                            telemetry = result.get("telemetry") or {}
                            server_latency = telemetry.get("server_infer_ms")
                            to_ms = lambda key: float(telemetry.get(key, 0)) / 1000.0
                            encode = to_ms("encode_us")
                            network = to_ms("net_wire_us")
                            worker_decode = to_ms("decode_us")
                            worker_queue = to_ms("queue_us")
                            model = to_ms("accel_exec_us")
                            session_total = to_ms("total_rtt_us")
                            worker_wall_us = int(telemetry.get("worker_wall_us", 0) or 0)
                            worker_overhead = (
                                max(0.0, worker_wall_us / 1000.0 - worker_decode - worker_queue - model)
                                if worker_wall_us else 0.0
                            )
                            worker_total = worker_wall_us / 1000.0 if worker_wall_us else (
                                worker_decode + worker_queue + model
                            )
                            client_decode = max(0.0, session_total - encode - network - worker_total)
                            stage_sum = (
                                encode + network + worker_decode + worker_queue + model
                                + worker_overhead + client_decode
                            )
                            stage_residual = session_total - stage_sum
                            outer_overhead = elapsed_ms - session_total
                            calls += 1
                            latencies_ms.append(elapsed_ms)
                            session_ms.append(session_total)
                            outer_overhead_ms.append(outer_overhead)
                            row_stages = {
                                "encode_ms": encode,
                                "network_ms": network,
                                "worker_decode_ms": worker_decode,
                                "worker_queue_ms": worker_queue,
                                "model_ms": model,
                                "worker_overhead_ms": worker_overhead,
                                "client_decode_ms": client_decode,
                                "stage_sum_ms": stage_sum,
                                "stage_residual_ms": stage_residual,
                            }
                            for name, value in row_stages.items():
                                stage_values[name].append(value)
                            if isinstance(server_latency, (int, float)) and math.isfinite(server_latency):
                                server_ms.append(float(server_latency))
                            writer.writerow((
                                calls, time.monotonic() - started_at, "ok", f"{elapsed_ms:.3f}",
                                f"{session_total:.3f}", f"{encode:.3f}", f"{network:.3f}",
                                f"{worker_decode:.3f}", f"{worker_queue:.3f}", f"{model:.3f}",
                                f"{worker_overhead:.3f}", f"{client_decode:.3f}", f"{stage_sum:.3f}",
                                f"{stage_residual:.3f}", f"{outer_overhead:.3f}",
                                telemetry.get("trace_id", ""), "",
                            ))
                            metrics_file.flush()
                            if recording is not None:
                                recording.set_time("elapsed", duration=time.monotonic() - recording_start)
                                recording.log("/soak/client_latency_ms", rr.Scalars(elapsed_ms))
                                if isinstance(server_latency, (int, float)) and math.isfinite(server_latency):
                                    recording.log("/soak/server_infer_ms", rr.Scalars(float(server_latency)))
                        except Exception as exc:  # noqa: BLE001 -- count and continue the soak
                            errors += 1
                            if "camera" in str(exc).lower() or "frame" in str(exc).lower():
                                camera_errors += 1
                            writer.writerow((
                                calls + errors, time.monotonic() - started_at, "error",
                                *([""] * 12), "", f"{type(exc).__name__}: {exc}",
                            ))
                            metrics_file.flush()
                            print(f"[soak] Request/capture error #{errors}: {type(exc).__name__}: {exc}", flush=True)
                            time.sleep(1.0)

                        now = time.monotonic()
                        if now - last_report >= 60.0:
                            recent = latencies_ms[-100:]
                            p50 = float(np.percentile(recent, 50)) if recent else float("nan")
                            p95 = float(np.percentile(recent, 95)) if recent else float("nan")
                            print(f"[soak] elapsed={(now-started_at)/3600:.2f}h calls={calls} errors={errors} "
                                  f"recent_client_ms_p50={p50:.0f} p95={p95:.0f}", flush=True)
                            last_report = now
            except KeyboardInterrupt:
                interrupted = True
                print("[soak] Interrupted; closing cameras and finalizing artifacts.", flush=True)
            finally:
                for camera in cameras.values():
                    camera.close()
    finally:
        if recording is not None:
            recording.disconnect()

    elapsed_sec = time.monotonic() - (soak_started_at or recording_start)
    def stats(values):
        if not values:
            return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None,
                    "p99_ms": None, "max_ms": None}
        return {
            "count": len(values),
            "mean_ms": float(np.mean(values)),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99)),
            "max_ms": float(np.max(values)),
        }
    summary = {
        "deployment": args.deployment,
        "model_family": args.policy_family,
        "requested_hours": args.soak_hours,
        "elapsed_sec": elapsed_sec,
        "predictions_ok": calls,
        "request_or_capture_errors": errors,
        "camera_errors": camera_errors,
        "interrupted": interrupted,
        "client_latency": stats(latencies_ms),
        "session_latency": stats(session_ms),
        "outer_overhead": stats(outer_overhead_ms),
        "per_request_stage_latency": {name: stats(values) for name, values in stage_values.items()},
        "server_infer_latency": stats(server_ms),
        "camera_frames": frame_counts if recording is not None else None,
        "rrd": str(output_path) if output_path is not None else None,
        "metrics_csv": str(metrics_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[soak] Complete: {calls} predictions, {errors} errors in {elapsed_sec/3600:.2f} h. "
          f"Summary: {summary_path}", flush=True)


def main():
    from omegaconf import OmegaConf
    from orchestral_session_bridge import (
        GR00T_YAM_ADAPTER, PRAXIS_HOLESAW_BIMANUAL, SINGLE_ARM_IN_14, TEMPORAL_JOINT_ADAPTER, TOOL_POSE_ADAPTER,
        TOOL_POSE_MATRIX_ADAPTER, TOOL_POSE_QUAT_ADAPTER, DECLARED_ADAPTER,
        OrchestralSessionHost, parse_noise_seed,
    )

    parser = argparse.ArgumentParser(description="Run or probe a staging holesaw policy.")
    parser.add_argument("--deployment", "--orchestral-deployment", default=DEFAULT_DEPLOYMENT,
                        help=f"Staging deployment ID (default: {DEFAULT_DEPLOYMENT})")
    parser.add_argument("--probe", action="store_true", help="Test inference using synthetic observations")
    parser.add_argument("--soak-hours", type=float, default=0.0,
                        help="Run a robot-free live-camera endpoint soak for this many hours")
    parser.add_argument("--noise-seed", type=parse_noise_seed, help="Fixed noise seed for each prediction")
    parser.add_argument("--praxis-holesaw-bimanual", action="store_true",
                        help="Select the Holesaw grasp-site rig for a checkpoint without a known layout")
    parser.add_argument("--semantics", type=Path,
                        help="Use this local declaration of what the values mean instead of the deployment's")
    parser.add_argument("--camera-map", type=parse_camera_map,
                        help="Override how a declared deployment's image inputs map to rig cameras (top, left, "
                             "right), e.g. images.wrist=left,images.left=top; by default they map by name")
    target, rollout_args = parser.parse_known_args()
    if not math.isfinite(target.soak_hours) or target.soak_hours < 0:
        parser.error("--soak-hours must be finite and nonnegative")
    client = Orchestral()
    try:
        for attempt in range(3):
            try:
                deployment = client.deployments.get(target.deployment)
                break
            except Exception as exc:
                if attempt == 2 or not any(code in str(exc) for code in ("HTTP 502", "HTTP 503", "HTTP 504")):
                    raise
                time.sleep(1.0 * (attempt + 1))
        model_id = deployment.model_id
        semantics = declared_semantics(client, deployment, target.semantics)
    finally:
        client._http.close()
    # The deployment's own declaration decides first; the family tables cover undeclared deployments.
    family = DECLARED_FAMILY if declares_tool_poses(semantics) else policy_family(model_id)
    if family is None:
        if target.soak_hours > 0 or target.probe:
            family = "generic"
        else:
            parser.error(f"{target.deployment} has no YAM joint-rollout adapter for model {model_id!r}")
    if target.noise_seed is not None and family not in NOISE_SEED_FAMILIES | {DECLARED_FAMILY}:
        parser.error(f"{family} does not support --noise-seed")
    if target.praxis_holesaw_bimanual and family != "praxis1":
        parser.error("--praxis-holesaw-bimanual requires a Praxis-1 checkpoint")

    if family == "pi05" and not target.probe and target.soak_hours <= 0:
        has_max_fail = any(arg.startswith("--max-prediction-failures") for arg in rollout_args)
        sys.argv = [
            "examples/yam/rtc_rollout.py",
            "--config-path", LEFT_CONFIG,
            "--right-config-path", RIGHT_CONFIG,
            "--orchestral-deployment", target.deployment,
            "--active-arm-side", "left",
            "--control-hz", "15",
            "--seconds", "300",
            *([] if has_max_fail else ["--max-prediction-failures", "3"]),
            *([] if target.noise_seed is None else ["--noise-seed", str(target.noise_seed)]),
            *rollout_args,
        ]
        runpy.run_path(sys.argv[0], run_name="__main__")
        return

    no_committed_families = {
        DECLARED_FAMILY, "praxis1", "gr00t", "molmoact2", "flux3-action",
        "longwam", "dw05", "fastwam", "aw0", "isaac05", "dexmal",
    }
    settings = argparse.ArgumentParser(prog=parser.prog)
    settings.add_argument("--seconds", type=float, default=300)
    # One action per control step: 15 Hz for the checkpoints trained on 15 Hz data, 30 Hz for
    # an Isaac 0.5 checkpoint in the release's bimanual layout.
    settings.add_argument("--control-hz", type=float)
    settings.add_argument("--instruction", help="default: the training instruction of the selected family")
    settings.add_argument("--committed-actions", action="store_true",
                          help="condition predictions on the queued commands; needed only for the families in "
                               "COMMITTED_ACTIONS_DEFAULT_OFF, all others always do")
    if family in no_committed_families:
        settings.add_argument("--no-committed-actions", action="store_true",
                              help="run without committed actions (uses crossfade chunk fusion by default)")
    settings.add_argument("--plan-rows", type=int,
                          help="rows of each chunk to execute before replanning (default: the family's, else the whole chunk)")
    settings.add_argument("--prefetch-lead-steps", type=int)
    # How successive action chunks are joined; chunk_fusion.py describes each mode.
    settings.add_argument("--chunk-fusion", choices=CHUNK_FUSION_MODES, default=None,
                          help="default: crossfade for dw05, splice otherwise (committed actions always splice)")
    settings.add_argument("--fusion-rows", type=int, default=None,
                          help="Ticks over which crossfade and rail move onto a new chunk (default: 4, or 5 for single-arm Praxis)")
    settings.add_argument("--shadow", action="store_true")
    settings.add_argument("--predict-timeout", type=float, default=2.5,
                          help="per-request transport timeout in seconds during the live rollout (default: 2.5)")
    settings.add_argument("--max-prediction-failures", type=int, default=3,
                          help="consecutive failed predictions to hold/redial through before ending (default: 3)")
    settings.add_argument("--rrd", type=Path, help="Rerun output path; opt in for soak runs")
    run_recording.add_arguments(settings)
    settings.add_argument("--metrics", type=Path, help="Soak CSV path (default: yam_eval_runs/soak/gr00t_soak_<timestamp>.metrics.csv)")
    args = settings.parse_args(rollout_args)
    committed_explicit = bool(args.committed_actions)
    chunk_fusion_explicit = args.chunk_fusion is not None
    fusion_rows_explicit = args.fusion_rows is not None
    args.deployment = target.deployment
    args.soak_hours = target.soak_hours
    args.policy_family = family
    args.praxis_holesaw_single_arm = family == "praxis1" and praxis_holesaw_single_arm(deployment.checkpoint_uri)
    args.praxis_holesaw_recipe_bimanual = (
        family == "praxis1"
        and not target.praxis_holesaw_bimanual
        and praxis_holesaw_recipe_bimanual(deployment.checkpoint_uri)
    )
    praxis_holesaw_ft = args.praxis_holesaw_single_arm or args.praxis_holesaw_recipe_bimanual
    holesaw_checkpoint = any(
        token in ((model_id or "") + " " + (getattr(deployment, "checkpoint_uri", "") or "")).lower()
        for token in ("holesaw", "conveyor")
    )
    args.dexmal_holesaw = family == "dexmal" and holesaw_checkpoint
    args.dw05_holesaw = family == "dw05" and holesaw_checkpoint
    args.joint1_offset = (
        float(np.pi) if family == "dexmal" and dexmal_legacy_pi_joint1(deployment.checkpoint_uri, model_id) else 0.0
    )
    if args.instruction is None:
        args.instruction = (HOLESAW_INSTRUCTION
                            if family in HOLESAW_FINE_TUNED_FAMILIES or holesaw_checkpoint
                            or praxis_holesaw_ft
                            or (family == "praxis1" and (target.praxis_holesaw_bimanual
                                                         or praxis_holesaw_bimanual(deployment.checkpoint_uri)))
                            else OmegaConf.load(LEFT_CONFIG).storage.language_instruction)
    if args.plan_rows is not None and args.plan_rows < 1:
        settings.error("--plan-rows must be at least 1")
    args.noise_seed = target.noise_seed
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        settings.error("--seconds must be positive and finite")
    if not math.isfinite(args.predict_timeout) or args.predict_timeout <= 0:
        settings.error("--predict-timeout must be positive and finite")
    if args.max_prediction_failures < 0:
        settings.error("--max-prediction-failures must be nonnegative")
    if args.control_hz is not None and (not math.isfinite(args.control_hz) or args.control_hz < 1):
        settings.error("--control-hz must be finite and at least 1")
    if not math.isfinite(args.soak_hours) or args.soak_hours < 0:
        settings.error("--soak-hours must be finite and nonnegative")
    if args.prefetch_lead_steps is not None and args.prefetch_lead_steps < 0:
        settings.error("--prefetch-lead-steps must be nonnegative")
    # Committed actions (RTC) need splice handoffs and at least one queued row.
    args.committed_actions = (
        not args.no_committed_actions if family == DECLARED_FAMILY else committed_enabled(family, args)
    )
    if args.fusion_rows is None:
        args.fusion_rows = (
            6 if (family in {DECLARED_FAMILY, "rho"} and not args.committed_actions)
            else 5 if (praxis_holesaw_ft and not args.committed_actions)
            else 3 if (family in {"gr00t", "molmoact2", "fastwam", "dexmal", "dw05"} and not args.committed_actions)
            else 4
        )
    if args.chunk_fusion is None:
        args.chunk_fusion = (
            "crossfade"
            if not args.committed_actions and (
                family == DECLARED_FAMILY
                or praxis_holesaw_ft
                or args.dexmal_holesaw
                or args.dw05_holesaw
                or getattr(args, "no_committed_actions", False) and family in {
                    "praxis1", "gr00t", "molmoact2", "flux3-action", "longwam", "fastwam", "aw0", "isaac05", "dexmal",
                }
            )
            else default_chunk_fusion(family, args.committed_actions)
        )
    if target.soak_hours <= 0 and args.committed_actions and (
            args.chunk_fusion != "splice" or args.prefetch_lead_steps == 0):
        settings.error("committed actions are on: use --chunk-fusion splice and --prefetch-lead-steps of at least 1")
    if family in COMMITTED_ACTIONS_DEFAULT_OFF and not args.committed_actions and target.soak_hours <= 0:
        print(f"Committed actions are off for {family} until its plugin supports them; "
              "pass --committed-actions to use them.", flush=True)
    if args.fusion_rows < 1:
        settings.error("--fusion-rows must be at least 1")
    if family == "verne" and not (target.probe or target.soak_hours > 0 or args.shadow):
        settings.error("Verne hardware rollout is disabled after unexpected motion; use --shadow to test its policy without sending joint commands")
    if family == "flux3-action" and target.soak_hours > 0 and not target.probe:
        settings.error("FLUX 3 Action requires robot command history; use --probe or a supervised --shadow rollout")
    adapter = {
        "gr00t": GR00T_YAM_ADAPTER,
        "flux3-action": TEMPORAL_JOINT_ADAPTER,
        "praxis1": PRAXIS_HOLESAW_BIMANUAL if (
            target.praxis_holesaw_bimanual or praxis_holesaw_bimanual(deployment.checkpoint_uri)
        ) else TOOL_POSE_MATRIX_ADAPTER,
        "verne": TOOL_POSE_ADAPTER,
        "rho": TOOL_POSE_QUAT_ADAPTER,
        "aw0": SINGLE_ARM_IN_14,
        "pi05": "pi05_yam_red_cap" if target.soak_hours <= 0 else "identity",
        DECLARED_FAMILY: DECLARED_ADAPTER,
    }.get(family, "identity")
    effective_cam_map = (
        target.camera_map or (semantics.get("camera_map") if isinstance(semantics, dict) else None)
        if family == DECLARED_FAMILY
        else None
    )
    host = OrchestralSessionHost(
        deployment_id=target.deployment, instruction=args.instruction, policy_adapter=adapter,
        allow_camera_subset=family != "pi05" or target.soak_hours > 0,
        camera_map=effective_cam_map,
    )
    try:
        identity = host.open()
        if (
            args.committed_actions
            and not committed_explicit
            and family in {DECLARED_FAMILY, "flux3-action", "dexmal"}
            and callable(getattr(host, "supports_committed_actions", None))
            and not host.supports_committed_actions()
        ):
            print(f"[rtc] Worker for {target.deployment} does not advertise committed actions; "
                  "switching to crossfade.", flush=True)
            args.committed_actions = False
            args.no_committed_actions = True
            if not chunk_fusion_explicit:
                args.chunk_fusion = "crossfade"
            if not fusion_rows_explicit:
                args.fusion_rows = 6 if family == DECLARED_FAMILY else 3 if family == "dexmal" else 4
        probe_state = None
        if family == DECLARED_FAMILY:
            grant = getattr(getattr(host, "_session", None), "grant", None)
            grant_semantics = getattr(getattr(grant, "io_spec", None), "semantics", None)
            if target.semantics is None and declares_tool_poses(grant_semantics):
                semantics = grant_semantics
            args.declared = holesaw_declared_poses(semantics, identity)
            if args.no_committed_actions:
                print("Committed actions are off for this declared Worker (--no-committed-actions).", flush=True)
            elif args.chunk_fusion != "splice":
                settings.error("committed actions need --chunk-fusion splice")
            probe_joints = np.r_[np.zeros(6), 0.5]
            probe_state = args.declared.state(probe_joints)
            # Warm the IK Jacobian/solver path before motor startup so Prediction 1 runs at steady-state latency.
            args.declared.actions(
                args.declared.committed(probe_joints[None]),
                np.array([0.01, 0.01, 0.01, -0.01, 0.01, 0.01, 0.5]),
            )
        if target.soak_hours <= 0:
            probe(host, family, args.instruction, committed_actions=args.committed_actions,
                  noise_seed=args.noise_seed, state=probe_state)
        if not target.probe:
            if args.soak_hours > 0:
                soak_endpoint(host, identity, args)
            else:
                rollout_joint_policy(host, identity, args)
    finally:
        host.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
