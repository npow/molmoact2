"""Managed YAM rollout CLI and deployment dispatcher over unified declarative contracts."""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import rollout_loop
import rtc_rollout
import run_recording
from chunk_fusion import MODES as CHUNK_FUSION_MODES
from committed_range import gr00t_conditioning_prefix
from gripper_aperture import clip_predicted_aperture
from orchestral import Orchestral
from policy_resolver import (
    CONTROL_HZ_30_FAMILIES,
    ISAAC_PARKED_RIGHT_ARM,
    PARKED_RIGHT_ARM_FAMILIES,
    PRAXIS_MAX_OBSERVED_ROWS,
    build_yam_policy_components,
    declares_tool_poses,
    default_chunk_fusion,
    dexmal_legacy_pi_joint1,
    holesaw_declared_poses,
    praxis_holesaw_bimanual,
    praxis_holesaw_recipe_bimanual,
    praxis_holesaw_single_arm,
    resolve_rollout_schedule,
)
from rollout_compare import record_settings
from rollout_soak import soak_endpoint as _run_soak_endpoint

DEFAULT_DEPLOYMENT = "steady-ape-3roj"
LEFT_CONFIG = "examples/yam/configs/pi05_holesaw_conveyor_left.yaml"
RIGHT_CONFIG = "examples/yam/configs/yam_deployment_right.yaml"

HOLESAW_INSTRUCTION = "Pick up the hole saws from the moving conveyor belt and place them in the red case"
DEXMAL_LEGACY_INSTRUCTION = "Pick three hole saws from the moving conveyor belt and place them in the red case."
HOLESAW_FINE_TUNED_FAMILIES = frozenset({"rho", "dreamzero", "fastwam", "dw05", "aw0", "declared"})
NOISE_SEED_FAMILIES = frozenset({"pi05", "flux3-action", "longwam", "praxis1"})
DECLARED_FAMILY = "declared"

FLUX_EE50_SEMANTICS_FILE = Path(__file__).with_name("configs") / "flux3_ee50_semantics.json"
VERNE_30HZ_SEMANTICS_FILE = Path(__file__).with_name("configs") / "verne_holesaw_semantics.json"

_SWAPPED_BIMANUAL_PARKED_STATE = np.array(
    [0.06576730, 0.37384747, 0.45302705, -0.13859866, 0.73765181, -0.05479971, -0.65852654, 0.009264],
    dtype=np.float32,
)

# (model ID prefix, family). Longer prefixes come before shorter ones ("flux3-action" before "flux3").
FAMILY_PREFIXES = (
    ("pi05", "pi05"),
    ("holesaw-api", "pi05"),
    ("gr00t", "gr00t"),
    ("molmoact2", "molmoact2"),
    ("dm05", "dexmal"),
    ("dexmal", "dexmal"),
    ("praxis1", "praxis1"),
    ("praxis-1", "praxis1"),
    ("verne", "verne"),
    ("isaac05", "isaac05"),
    ("flux3-action", "flux3-action"),
    ("flux3", "flux3-action"),
    ("longwam", "longwam"),
    ("long-wam", "longwam"),
    ("rho", "rho"),
    ("dreamzero", "dreamzero"),
    ("fastwam", "fastwam"),
    ("dw05", "dw05"),
    ("aw0", "aw0"),
)

_TAILNET_CONFIGURED = False


def _configure_tailnet_timeouts() -> None:
    """Extend userspace Tailscale join/up timeouts for shop-floor cellular/Wi-Fi links."""
    global _TAILNET_CONFIGURED
    if _TAILNET_CONFIGURED:
        return
    from orchestral.core.tailnet import ManagedTailnetNode, TailscaleCli

    orig_init = ManagedTailnetNode.__init__
    orig_run = TailscaleCli.run

    def initialize_node(self, *args, **kwargs):
        kwargs.setdefault("join_timeout_s", 120.0)
        orig_init(self, *args, **kwargs)

    def run_tailscale(self, *args, timeout=10.0):
        if args and args[0] == "up":
            timeout = max(float(timeout), 90.0)
        return orig_run(self, *args, timeout=timeout)

    ManagedTailnetNode.__init__ = initialize_node
    TailscaleCli.run = run_tailscale
    _TAILNET_CONFIGURED = True


def _ee50_checkpoint(deployment) -> bool:
    ref = ((getattr(deployment, "checkpoint_uri", "") or "") + " " + (getattr(deployment, "model_id", "") or "")).lower()
    return "ee50" in ref


def _verne_30hz_checkpoint(deployment) -> bool:
    ref = ((getattr(deployment, "checkpoint_uri", "") or "") + " " + (getattr(deployment, "model_id", "") or "")).lower()
    return "verne" in ref and "30hz" in ref


def policy_family(model_id: str) -> str | None:
    """Select a YAM action adapter using the registered model ID."""
    name = model_id.lower()
    for prefix, family in FAMILY_PREFIXES:
        if name == prefix or name.startswith(prefix + "-"):
            return family
    return None


def declared_semantics(client, deployment, path=None):
    """Return a local semantics override if given, else inspect the deployment's checkpoint."""
    if path is not None:
        print(f"[semantics] Using the local declaration {path} instead of the deployment's.", flush=True)
        return json.loads(Path(path).read_text())
    if not getattr(deployment, "checkpoint_uri", ""):
        return None
    options = (getattr(deployment, "data", None) or {}).get("checkpoint_options") or {}
    reply = client._http.post(
        "/v1alpha1/checkpoints:inspect",
        timeout=180,
        json={"checkpointUri": deployment.checkpoint_uri, "checkpointOptions": {k: str(v) for k, v in options.items()}},
    )
    if getattr(reply, "status_code", 200) in (400, 404):
        message = (
            reply.json() if reply.headers.get("content-type", "").startswith("application/json") else {}
        ).get("message") or reply.text
        if _ee50_checkpoint(deployment) and FLUX_EE50_SEMANTICS_FILE.is_file():
            print(
                f"[semantics] Control-plane inspect returned {reply.status_code} ({message}) for "
                f"{deployment.checkpoint_uri}; using {FLUX_EE50_SEMANTICS_FILE}.",
                flush=True,
            )
            return json.loads(FLUX_EE50_SEMANTICS_FILE.read_text())
        if _verne_30hz_checkpoint(deployment) and VERNE_30HZ_SEMANTICS_FILE.is_file():
            print(
                f"[semantics] Control-plane inspect returned {reply.status_code} ({message}) for "
                f"{deployment.checkpoint_uri}; using {VERNE_30HZ_SEMANTICS_FILE}.",
                flush=True,
            )
            return json.loads(VERNE_30HZ_SEMANTICS_FILE.read_text())
        print(
            f"[semantics] Cannot inspect {deployment.checkpoint_uri} ({message}); using bundled presets.",
            flush=True,
        )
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


def parse_camera_map(text: str) -> dict[str, str]:
    """``input=role,...``: which rig camera (top, left, right) feeds each image input."""
    pairs = [item.split("=", 1) for item in text.split(",") if item]
    if any(len(pair) != 2 for pair in pairs):
        raise argparse.ArgumentTypeError("use input=role pairs, e.g. images.wrist=left,images.left=top")
    return {name.strip(): role.strip() for name, role in pairs}


def placeholder_state(family: str, dimension: int) -> np.ndarray:
    if family == "praxis1":
        if dimension == 16:
            return np.r_[
                _SWAPPED_BIMANUAL_PARKED_STATE,
                np.array([0.7, -0.23, 0.38, 1, 0, 0, 0, 0.5], dtype=np.float32),
            ]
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


def committed_contract(family: str, identity) -> str:
    """What a Worker must accept as ``committed_actions`` for this family."""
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
    return (
        f"a committed_actions input of shape (k, {width}), 1 <= k < {horizon}, holding {space}, "
        "and a returned chunk whose first k rows equal it exactly"
    )


def require_committed_actions(host, family: str) -> None:
    """Committed actions (RTC) are mandatory when enabled: a Worker without them is refused before motion."""
    if not host.supports_committed_actions():
        model = host.identity.get("model_ref") or family
        raise SystemExit(
            f"The {family} Worker ({model}) does not support committed actions, which every Worker must. "
            f"Its plugin must implement {committed_contract(family, host.identity)}."
        )


def committed_enabled(family: str, args) -> bool:
    """Committed actions (RTC) are on by default across all families unless --no-committed-actions is passed."""
    if getattr(args, "no_committed_actions", False):
        return False
    if family == DECLARED_FAMILY:
        return bool(getattr(args, "committed_actions", True))
    return True


def probe(host, family: str, instruction: str, *, committed_actions: bool = True, noise_seed=None, state=None) -> None:
    if committed_actions:
        require_committed_actions(host, family)
    if family == "pi05" and noise_seed is None:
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
        print(
            f"Staging {family} returned a finite {expected[0]} × {expected[1]} action chunk "
            f"using {', '.join(camera_mapping.values())}.",
            flush=True,
        )
        return
    prefix = actions[:1].copy()
    if family in {"rho", "verne"}:
        prefix[:, -1] = np.clip(prefix[:, -1], 0, 1)
    elif family == "gr00t":
        prefix = gr00t_conditioning_prefix(prefix)
    elif family != "praxis1":
        prefix[:, 6] = np.clip(prefix[:, 6], 0, 1)
    if family in PARKED_RIGHT_ARM_FAMILIES and expected[1] == 14:
        prefix[:, 7:] = ISAAC_PARKED_RIGHT_ARM
    continued = np.asarray(
        host.session.predict(**predict, **noise, committed_actions=prefix).actions,
        dtype=np.float32,
    )
    if continued.shape != expected or not np.isfinite(continued).all() or not np.array_equal(continued[:1], prefix):
        raise SystemExit(f"{family} did not return a finite chunk preserving the committed action.")
    if family == "flux3-action":
        clip_predicted_aperture(continued[:, 6], family)
    host.begin_episode()
    print(
        f"Staging {family} returned a finite {expected[0]} × {expected[1]} action chunk "
        f"using {', '.join(camera_mapping.values())} and preserved a committed row.",
        flush=True,
    )


def soak_endpoint(host, identity, args) -> None:
    _run_soak_endpoint(host, identity, args, left_config_path=LEFT_CONFIG, placeholder_state_fn=placeholder_state)


def rollout_joint_policy(host, identity, args) -> None:
    import rerun as rr
    from launch_yaml_eval_molmoact import (
        _build_env,
        resolve_bimanual_execution_mask,
        validate_bimanual_model_arm_order,
    )
    from omegaconf import OmegaConf

    family = args.policy_family
    checked_shape = (identity["action_horizon"], identity["action_dim"])
    bimanual_layout = family in PARKED_RIGHT_ARM_FAMILIES and (identity["state_dim"], checked_shape[1]) == (14, 14)
    praxis_bimanual = family == "praxis1" and identity["state_dim"] == 16
    declared = getattr(args, "declared", None)
    state_width, action_width = {
        "praxis1": (16, 26) if praxis_bimanual else (8, 13),
        "verne": (7, 10),
        "rho": (8, 8),
        "aw0": (14, 14),
    }.get(family, (14, 14) if bimanual_layout else (7, 7))
    if declared is not None:
        state_width, action_width = identity["state_dim"], checked_shape[1]
    if identity["state_dim"] != state_width or checked_shape[1] != action_width or checked_shape[0] <= 0:
        raise SystemExit(f"Unexpected {family} contract for YAM: {checked_shape}")

    praxis_holesaw_ft = bool(
        getattr(args, "praxis_holesaw_single_arm", False) or getattr(args, "praxis_holesaw_recipe_bimanual", False)
    )
    semantics = getattr(args, "semantics_doc", None)
    committed = committed_enabled(family, args)
    schedule = resolve_rollout_schedule(
        family,
        identity,
        declared=declared,
        semantics=semantics,
        control_hz=args.control_hz,
        committed_actions=committed,
        no_committed_actions=bool(getattr(args, "no_committed_actions", False)),
        chunk_fusion=args.chunk_fusion,
        fusion_rows=getattr(args, "fusion_rows", None),
        plan_rows=getattr(args, "plan_rows", None),
        prefetch_lead_steps=args.prefetch_lead_steps,
        praxis_holesaw_ft=praxis_holesaw_ft,
    )
    args.control_hz = schedule.control_hz
    args.chunk_fusion = schedule.chunk_fusion
    args.fusion_rows = schedule.fusion_rows
    committed = schedule.committed_actions
    plan_rows = schedule.plan_rows
    if plan_rows > checked_shape[0]:
        raise SystemExit(f"--plan-rows must not exceed the chunk length ({checked_shape[0]})")
    lead_steps = schedule.lead_steps
    if lead_steps >= plan_rows:
        raise SystemExit(f"--prefetch-lead-steps must be below the rollout plan length ({plan_rows})")
    if committed and (args.chunk_fusion != "splice" or lead_steps < 1):
        raise SystemExit("Committed actions are on: use --chunk-fusion splice and at least one prefetch lead step.")

    enable_cond = (
        family in HOLESAW_FINE_TUNED_FAMILIES
        or praxis_holesaw_ft
        or bool(getattr(args, "holesaw_task", False))
    )
    pose_actions, joint_actions, joint_conditioner, temporal_history, sem_contract = build_yam_policy_components(
        family,
        identity,
        control_hz=args.control_hz,
        declared=declared,
        semantics=semantics,
        policy_adapter=identity.get("policy_adapter"),
        checkpoint_uri=getattr(args, "checkpoint_uri", ""),
        model_id=getattr(args, "model_id", ""),
        praxis_single_arm=bool(getattr(args, "praxis_holesaw_single_arm", False)),
        praxis_recipe_bimanual=bool(getattr(args, "praxis_holesaw_recipe_bimanual", False)),
        joint1_offset=getattr(args, "joint1_offset", None),
        enable_joint_conditioner=enable_cond,
    )

    left = OmegaConf.to_container(OmegaConf.load(LEFT_CONFIG), resolve=True)
    right = OmegaConf.to_container(OmegaConf.load(RIGHT_CONFIG), resolve=True)
    validate_bimanual_model_arm_order(left, right)
    mask = resolve_bimanual_execution_mask(
        bimanual=True,
        active_arm_side="left",
        execution_mode="shadow" if args.shadow else "active_arm_hold",
        both_arm_max_delta=([0.5] * 6 + [1.0]) * 2,
    )
    rig_cameras = {"top": "front_camera", "left": "left_camera", "right": "right_camera"}
    camera_mapping = identity["camera_mapping"]
    bindings = {name: f"{rig_cameras[role]}_rgb" for role, name in camera_mapping.items()}
    for role in rig_cameras.keys() - camera_mapping.keys():
        left["sensors"]["cameras"][rig_cameras[role]]["enabled"] = False
    in_sim = bool(
        os.environ.get("ORCHESTRAL_REALTIME_ROBOT_SOCKET") or os.environ.get("ORC_REALTIME_ROBOT_SOCKET")
    )
    if in_sim:
        print(
            f"[sim] {family} left-arm simulated rollout at {args.control_hz:g} Hz. Instruction: {args.instruction!r}.",
            flush=True,
        )
    else:
        input(
            f"{family} left-arm rollout at {args.control_hz:g} Hz. Instruction: {args.instruction!r}. "
            "Clear the workspace, then press Enter to start (Ctrl+C stops)... "
        )
    output_path = (
        args.rrd.expanduser().resolve()
        if args.rrd
        else Path("yam_eval_runs/rerun") / f"{args.deployment}_{datetime.now().astimezone():%Y%m%d_%H%M%S}.rrd"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        "deployment": args.deployment,
        "family": args.policy_family,
        "control_hz": args.control_hz,
        "chunk_fusion": args.chunk_fusion,
        "fusion_rows": args.fusion_rows,
        "prefetch_lead_steps": lead_steps,
        "committed_actions": committed,
        "execution_mode": "shadow" if args.shadow else "active_arm_hold",
        "seconds": args.seconds,
        "noise_seed": args.noise_seed,
        "instruction": args.instruction,
        "plan_rows": plan_rows,
    }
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
            recording.save(output_path, default_blueprint=rollout_loop.record_blueprint(bindings, control_trace=True))
            recording.log(
                "/task/instruction",
                rr.TextDocument(f"# Task instruction\n\n{args.instruction}", media_type="text/markdown"),
                static=True,
            )
            with TemporaryDirectory(prefix="holesaw-rollout-") as config_dir, ExitStack() as stack:
                left_config = Path(config_dir) / "left.yaml"
                OmegaConf.save(OmegaConf.create(left), left_config)
                trace_ref = [None]
                env, *_ = _build_env(
                    SimpleNamespace(
                        config_path=left_config,
                        right_config_path=RIGHT_CONFIG,
                        control_hz=args.control_hz,
                        max_steps=None,
                    ),
                    camera_frame_callback=lambda camera, frame, timestamp: (
                        run_recording.current().frame(camera, frame, captured_ns=run_recording.ns(timestamp)),
                        rollout_loop.record_camera_frame(
                            recording,
                            camera_paths,
                            frame_counts,
                            count_lock,
                            recording_start,
                            camera,
                            frame,
                            timestamp,
                            trace=trace_ref[0],
                        ),
                    ),
                )
                trace = None
                try:
                    predict_timeout = getattr(args, "predict_timeout", 2.5)
                    max_prediction_failures = getattr(args, "max_prediction_failures", 3)
                    timestamp_observations = bool(sem_contract["episode_time"])
                    image_fit = sem_contract["camera_fit"]
                    gripper_target_kind = sem_contract["gripper_target_kind"]
                    warm_call_ms = None
                    if callable(getattr(env, "get_obs", None)) and callable(getattr(host.session, "predict", None)):
                        from temporal_joint_history import TemporalJointHistory

                        if in_sim and callable(getattr(env, "initial_joint_positions", None)):
                            frames = {
                                name: np.zeros((*shape, 3), dtype=np.uint8)
                                for name, shape in host.session.grant.io_spec.cameras.items()
                            }
                            measured = mask.validate_state(env.initial_joint_positions(), name="policy input state")
                        else:
                            obs = env.get_obs()
                            frames = rollout_loop.frames_for_policy(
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
                                _, warm_elapsed = rollout_loop.checked_chunk(
                                    host.session,
                                    warm_cameras,
                                    measured[:7].copy(),
                                    args.instruction,
                                    episode_start=True,
                                    action_shape=checked_shape,
                                    model_label=family,
                                    pose_actions=pose_actions,
                                    joint_actions=joint_actions,
                                    observation_time=0.0 if timestamp_observations else None,
                                    max_plan_rows=plan_rows,
                                    history_inputs=history_inputs,
                                    noise_seed=args.noise_seed,
                                    predict_timeout=warmup_timeout,
                                    joint_conditioner=joint_conditioner,
                                )
                                warm_call_ms = warm_elapsed * 1000.0
                                print(f"[{family.lower()}] Post-CAN live warmup ready in {warm_call_ms:.0f} ms.", flush=True)
                                break
                            except Exception as error:
                                if attempt == 2:
                                    raise
                                print(
                                    f"[{family.lower()}] Post-CAN warmup stalled ({type(error).__name__}: {error}); "
                                    "re-opening QUIC transport...",
                                    flush=True,
                                )
                        transport = getattr(host.session, "_transport", None)
                        if isinstance(getattr(transport, "_timeout_s", None), (int, float)):
                            transport._timeout_s = float(predict_timeout)
                        if callable(getattr(host.session, "new_episode", None)):
                            host.session.new_episode()
                    trace = rollout_loop.RolloutTrace(recording, recording_start, host.session)
                    trace_ref[0] = trace
                    stack.enter_context(
                        run_recording.recording(args, loop="managed", model=family, prompt=args.instruction, **settings)
                    ).attach(host.session)
                    try:
                        if callable(getattr(env, "align_tick", None)):
                            env.align_tick()
                        praxis_single_arm_stateless = bool(getattr(args, "praxis_holesaw_single_arm", False))
                        rollout_loop.run(
                            env,
                            host.session,
                            mask,
                            seconds=args.seconds,
                            instruction=args.instruction,
                            shadow=args.shadow,
                            lead_steps=lead_steps,
                            camera_bindings=bindings,
                            history_offsets=(),
                            control_hz=args.control_hz,
                            action_shape=checked_shape,
                            model_label=family,
                            pose_actions=pose_actions,
                            joint_actions=joint_actions,
                            timestamp_observations=timestamp_observations,
                            max_plan_rows=plan_rows,
                            temporal_history=temporal_history,
                            chunk_fusion=args.chunk_fusion,
                            fusion_rows=args.fusion_rows,
                            hold_gripper_rows=schedule.hold_gripper_rows,
                            trace=trace,
                            committed_actions=committed,
                            stream_observations=(
                                sem_contract["frame_stream"]
                                if sem_contract["frame_stream"] is not None
                                else (family in {"longwam", "praxis1"} and not praxis_single_arm_stateless)
                            ),
                            max_observed_rows=PRAXIS_MAX_OBSERVED_ROWS if family == "praxis1" else None,
                            noise_seed=args.noise_seed,
                            predict_timeout=predict_timeout,
                            max_prediction_failures=max_prediction_failures,
                            command_substeps=1 if in_sim else max(1, round(60 / args.control_hz)),
                            initial_call_ms=warm_call_ms,
                            image_fit=image_fit,
                            joint_conditioner=joint_conditioner,
                            gripper_target_kind=gripper_target_kind,
                        )
                    except KeyboardInterrupt:
                        pass
                finally:
                    try:
                        env.close()
                    finally:
                        try:
                            if trace is not None:
                                trace.stop()
                        finally:
                            stack.close()
    finally:
        recording.disconnect()
    print(
        f"[rerun] Saved {', '.join(f'{name}={count}' for name, count in frame_counts.items())} frames to {output_path}",
        flush=True,
    )


def main() -> None:
    from omegaconf import OmegaConf
    from orchestral_session_bridge import (
        DECLARED_ADAPTER,
        GR00T_YAM_ADAPTER,
        PRAXIS_HOLESAW_BIMANUAL,
        SINGLE_ARM_IN_14,
        TEMPORAL_JOINT_ADAPTER,
        TOOL_POSE_ADAPTER,
        TOOL_POSE_MATRIX_ADAPTER,
        TOOL_POSE_QUAT_ADAPTER,
        OrchestralSessionHost,
        parse_noise_seed,
    )

    _configure_tailnet_timeouts()

    parser = argparse.ArgumentParser(description="Run or probe a staging holesaw policy.")
    parser.add_argument(
        "--deployment",
        "--orchestral-deployment",
        default=DEFAULT_DEPLOYMENT,
        help=f"Staging deployment ID (default: {DEFAULT_DEPLOYMENT})",
    )
    parser.add_argument("--probe", action="store_true", help="Test inference using synthetic observations")
    parser.add_argument("--soak-hours", type=float, default=0.0, help="Run a robot-free live-camera endpoint soak")
    parser.add_argument("--noise-seed", type=parse_noise_seed, help="Fixed noise seed for each prediction")
    parser.add_argument(
        "--praxis-holesaw-bimanual",
        action="store_true",
        help="Select the Holesaw grasp-site rig for a checkpoint without a known layout",
    )
    parser.add_argument("--semantics", type=Path, help="Use a local semantics declaration instead of the deployment's")
    parser.add_argument(
        "--camera-map",
        type=parse_camera_map,
        help="Override how a declared deployment's image inputs map to rig cameras (top, left, right)",
    )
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

    family = DECLARED_FAMILY if declares_tool_poses(semantics) else policy_family(model_id)
    if family is None:
        if target.soak_hours > 0 or target.probe:
            family = "generic"
        else:
            parser.error(f"{target.deployment} has no YAM rollout adapter for model {model_id!r}")
    if target.noise_seed is not None and family not in NOISE_SEED_FAMILIES | {DECLARED_FAMILY}:
        parser.error(f"{family} does not support --noise-seed")
    if target.praxis_holesaw_bimanual and family != "praxis1":
        parser.error("--praxis-holesaw-bimanual requires a Praxis-1 checkpoint")

    if family == "pi05" and not target.probe and target.soak_hours <= 0:
        has_max_fail = any(arg.startswith("--max-prediction-failures") for arg in rollout_args)
        rtc_argv = [
            "--config-path",
            LEFT_CONFIG,
            "--right-config-path",
            RIGHT_CONFIG,
            "--orchestral-deployment",
            target.deployment,
            "--active-arm-side",
            "left",
            "--control-hz",
            "15",
            "--seconds",
            "300",
            *([] if has_max_fail else ["--max-prediction-failures", "3"]),
            *([] if target.noise_seed is None else ["--noise-seed", str(target.noise_seed)]),
            *rollout_args,
        ]
        rtc_rollout.main(rtc_argv)
        return

    no_committed_families = {
        DECLARED_FAMILY,
        "praxis1",
        "gr00t",
        "molmoact2",
        "flux3-action",
        "longwam",
        "dw05",
        "fastwam",
        "aw0",
        "isaac05",
        "dexmal",
        "rho",
        "dreamzero",
    }
    settings = argparse.ArgumentParser(prog=parser.prog)
    settings.add_argument("--seconds", type=float, default=300)
    settings.add_argument("--control-hz", type=float)
    settings.add_argument("--instruction", help="default: the training instruction of the selected family")
    settings.add_argument(
        "--committed-actions",
        action="store_true",
        help="require committed actions (RTC) explicitly without falling back to crossfade",
    )
    if family in no_committed_families:
        settings.add_argument(
            "--no-committed-actions",
            action="store_true",
            help="run without committed actions (uses crossfade chunk fusion by default)",
        )
    settings.add_argument("--plan-rows", type=int)
    settings.add_argument("--prefetch-lead-steps", type=int)
    settings.add_argument("--chunk-fusion", choices=CHUNK_FUSION_MODES, default=None)
    settings.add_argument("--fusion-rows", type=int, default=None)
    settings.add_argument("--shadow", action="store_true")
    settings.add_argument("--predict-timeout", type=float, default=2.5)
    settings.add_argument("--max-prediction-failures", type=int, default=3)
    settings.add_argument("--rrd", type=Path, help="Rerun output path; opt in for soak runs")
    run_recording.add_arguments(settings)
    settings.add_argument("--metrics", type=Path, help="Soak CSV path")
    args = settings.parse_args(rollout_args)

    committed_explicit = bool(args.committed_actions)
    chunk_fusion_explicit = args.chunk_fusion is not None
    fusion_rows_explicit = args.fusion_rows is not None
    args.deployment = target.deployment
    args.soak_hours = target.soak_hours
    args.policy_family = family
    args.semantics_doc = semantics
    args.model_id = model_id or ""
    args.checkpoint_uri = getattr(deployment, "checkpoint_uri", "") or ""
    args.praxis_holesaw_single_arm = family == "praxis1" and praxis_holesaw_single_arm(deployment.checkpoint_uri)
    args.praxis_holesaw_recipe_bimanual = (
        family == "praxis1"
        and not target.praxis_holesaw_bimanual
        and praxis_holesaw_recipe_bimanual(deployment.checkpoint_uri)
    )
    praxis_holesaw_ft = args.praxis_holesaw_single_arm or args.praxis_holesaw_recipe_bimanual
    args.holesaw_task = any(
        token in ((model_id or "") + " " + args.checkpoint_uri).lower()
        for token in ("holesaw", "conveyor", "yam-ho")
    )

    if args.instruction is None:
        args.instruction = (
            DEXMAL_LEGACY_INSTRUCTION
            if family == "dexmal" and dexmal_legacy_pi_joint1(deployment.checkpoint_uri, model_id)
            else HOLESAW_INSTRUCTION
            if family in HOLESAW_FINE_TUNED_FAMILIES
            or args.holesaw_task
            or praxis_holesaw_ft
            or (family == "praxis1" and (target.praxis_holesaw_bimanual or praxis_holesaw_bimanual(deployment.checkpoint_uri)))
            else OmegaConf.load(LEFT_CONFIG).storage.language_instruction
        )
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

    args.no_committed_actions = bool(getattr(args, "no_committed_actions", False))
    args.committed_actions = not args.no_committed_actions
    est_hz = float(
        args.control_hz
        or (semantics.get("control_rate_hz") if isinstance(semantics, dict) else None)
        or (30.0 if family in CONTROL_HZ_30_FAMILIES | {DECLARED_FAMILY} else 15.0)
    )
    if args.fusion_rows is None:
        args.fusion_rows = 4 if args.committed_actions else max(3, round(0.20 * est_hz))
    if args.chunk_fusion is None:
        args.chunk_fusion = default_chunk_fusion(args.committed_actions)
    if target.soak_hours <= 0 and args.committed_actions and (
        args.chunk_fusion != "splice" or args.prefetch_lead_steps == 0
    ):
        settings.error("committed actions are on: use --chunk-fusion splice and --prefetch-lead-steps of at least 1")
    if args.fusion_rows < 1:
        settings.error("--fusion-rows must be at least 1")
    if family == "verne" and not (target.probe or target.soak_hours > 0 or args.shadow):
        settings.error(
            "Verne hardware rollout is disabled after unexpected motion; use --shadow to test its policy without sending joint commands"
        )
    if family == "flux3-action" and target.soak_hours > 0 and not target.probe:
        settings.error("FLUX 3 Action requires robot command history; use --probe or a supervised --shadow rollout")

    adapter = {
        "gr00t": GR00T_YAM_ADAPTER,
        "flux3-action": TEMPORAL_JOINT_ADAPTER,
        "praxis1": PRAXIS_HOLESAW_BIMANUAL
        if (target.praxis_holesaw_bimanual or praxis_holesaw_bimanual(deployment.checkpoint_uri))
        else TOOL_POSE_MATRIX_ADAPTER,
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
    needs_timestamp = family in {"isaac05", "verne"} or bool(
        isinstance(semantics, dict) and semantics.get("episode_time")
    )
    host_enc_kw = {"observation_encoding": "jpeg"} if needs_timestamp else {}
    host = OrchestralSessionHost(
        deployment_id=target.deployment,
        instruction=args.instruction,
        policy_adapter=adapter,
        allow_camera_subset=family != "pi05" or target.soak_hours > 0,
        camera_map=effective_cam_map,
        **host_enc_kw,
    )
    try:
        identity = host.open()
        if (
            args.committed_actions
            and not committed_explicit
            and callable(getattr(host, "supports_committed_actions", None))
            and not host.supports_committed_actions()
        ):
            print(
                f"[rtc] Worker for {target.deployment} does not advertise committed actions; switching to crossfade.",
                flush=True,
            )
            args.committed_actions = False
            args.no_committed_actions = True
            if not chunk_fusion_explicit:
                args.chunk_fusion = "crossfade"
            if not fusion_rows_explicit:
                args.fusion_rows = max(3, round(0.20 * est_hz))
        probe_state = None
        if family == DECLARED_FAMILY:
            grant = getattr(getattr(host, "_session", None), "grant", None)
            grant_semantics = getattr(getattr(grant, "io_spec", None), "semantics", None)
            if target.semantics is None and declares_tool_poses(grant_semantics):
                semantics = grant_semantics
                args.semantics_doc = semantics
            args.declared = holesaw_declared_poses(semantics, identity)
            if args.no_committed_actions:
                print("Committed actions are off for this declared Worker (--no-committed-actions).", flush=True)
            elif args.chunk_fusion != "splice":
                settings.error("committed actions need --chunk-fusion splice")
            probe_joints = np.r_[np.zeros(6), 0.5]
            probe_state = args.declared.state(probe_joints)
            args.declared.actions(
                args.declared.committed(probe_joints[None]),
                np.array([0.01, 0.01, 0.01, -0.01, 0.01, 0.01, 0.5]),
            )
        if target.soak_hours <= 0:
            probe(
                host,
                family,
                args.instruction,
                committed_actions=args.committed_actions,
                noise_seed=args.noise_seed,
                state=probe_state,
            )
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
