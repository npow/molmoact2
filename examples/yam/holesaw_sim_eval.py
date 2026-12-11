"""Closed-loop MuJoCo evaluation harness for YAM Holesaw conveyor controllers and Orchestral policies.

All physical MuJoCo scene construction, stepping, camera rendering, case-landing checks, and MP4
encoding live in ``holesaw_sim_env.py`` (``HolesawSimEnv``). This module layers:
1. ``run_simulation``: analytical ``HolesawConveyorController`` evaluation from overhead RGB.
2. ``run_policy_simulation``: Orchestral policy evaluation in either deterministic ``lockstep``
   mode or wall-clock ``realtime`` mode (via ``SimHost`` + ``OrchestralSimRobotEnv`` + ``rollout_loop``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from holesaw_conveyor_controller import (
    YAM_JOINT_MAX,
    YAM_JOINT_MIN,
    HolesawBeltCalib,
    HolesawConveyorController,
    draw_debug_overlay,
)
from holesaw_sim_env import (
    BELT_CENTER_X,
    BELT_HALF_WIDTH,
    BELT_TOP_Z,
    CASE_CENTER_X,
    CASE_CENTER_Y,
    DEFAULT_INSTRUCTION,
    FINGER_MAX_Q,
    POLICY_CASE_CENTER_Y,
    POLICY_HOME_Q7,
    ROLE_TO_RIG_CAMERA,
    HolesawSimEnv,
    _project_world_point,
    is_inside_red_case,
)
from holesaw_sim_env import (
    build_holesaw_sim_model as _env_build_holesaw_sim_model,
)


def build_holesaw_sim_model(
    *,
    belt_speed_mps: float = 0.095,
    include_wrist_mount: bool = True,
    policy_rig_cameras: bool = False,
    max_seconds: float = 34.0,
) -> tuple[mujoco.MjModel, list[str], list[str]]:
    return _env_build_holesaw_sim_model(
        belt_speed_mps=belt_speed_mps,
        include_wrist_mount=include_wrist_mount,
        policy_rig_cameras=policy_rig_cameras,
        max_seconds=max_seconds,
    )


def _is_inside_red_case(pos: np.ndarray, *, case_center_y: float = CASE_CENTER_Y, clamshell: bool = False) -> bool:
    return is_inside_red_case(pos, case_center_y=case_center_y, clamshell=clamshell)


def calibrate_sim_camera(model: mujoco.MjModel, data: mujoco.MjData) -> HolesawBeltCalib:
    """Calibrate ``HolesawBeltCalib`` using ONLY 4 belt-plane points (exact 4-point rig calibration)."""
    mujoco.mj_forward(model, data)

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

    inset = BELT_HALF_WIDTH - 0.015
    poly_world = [
        np.array([BELT_CENTER_X + inset, 0.72, BELT_TOP_Z]),
        np.array([BELT_CENTER_X + inset, -0.25, BELT_TOP_Z]),
        np.array([BELT_CENTER_X - inset, -0.25, BELT_TOP_Z]),
        np.array([BELT_CENTER_X - inset, 0.72, BELT_TOP_Z]),
    ]
    poly_px = tuple(
        (int(np.clip(round(u), 0, 639)), int(np.clip(round(v), 0, 479)))
        for u, v in (_project_world_point(model, data, "overhead_cam", p) for p in poly_world)
    )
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
        z_grasp=BELT_TOP_Z + 0.025,
        z_hover=0.095,
        z_lift=0.145,
        drop_center=(CASE_CENTER_X, CASE_CENTER_Y, 0.055),
    )


def run_simulation(
    *,
    belt_speed_mps: float = 0.095,
    target_count: int = 3,
    max_seconds: float = 34.0,
    control_hz: float = 60.0,
    cam_hz: float = 30.0,
    out_video: Path | None = None,
    video_fps: int = 15,
) -> dict[str, Any]:
    """Run closed-loop MuJoCo physics sim using the analytical ``HolesawConveyorController``."""
    model, holesaw_names, distractor_names = build_holesaw_sim_model(belt_speed_mps=belt_speed_mps)
    data = mujoco.MjData(model)

    calib = calibrate_sim_camera(model, data)
    ctrl = HolesawConveyorController(calib, target_count=target_count, lead_time_s=0.035, verify_grasp=True)

    ready_q7 = ctrl.ready_joints()
    arm_qids = [model.jnt_qposadr[model.joint(f"joint{i}").id] for i in range(1, 7)]
    j7_qid = model.jnt_qposadr[model.joint("joint7").id]
    j8_qid = model.jnt_qposadr[model.joint("joint8").id]
    for k, qid in enumerate(arm_qids):
        data.qpos[qid] = float(ready_q7[k])
        data.ctrl[k] = float(ready_q7[k])
    data.qpos[j7_qid] = data.qpos[j8_qid] = data.ctrl[6] = data.ctrl[7] = FINGER_MAX_Q * float(ready_q7[6])
    data.ctrl[8] = float(belt_speed_mps)
    data.qvel[model.jnt_dofadr[model.joint("belt_slide").id]] = float(belt_speed_mps)
    for bname in holesaw_names + distractor_names:
        dof_adr = model.jnt_dofadr[model.joint(f"{bname}_free").id]
        data.qvel[dof_adr + 1] = -float(belt_speed_mps)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=480, width=640)
    phys_dt = float(model.opt.timestep)
    ctrl_steps = max(1, round((1.0 / control_hz) / phys_dt))
    cam_stride = max(1, round(control_hz / cam_hz))
    vid_stride = max(1, round(control_hz / video_fps))

    n_ticks = round(max_seconds * control_hz)
    frames_out: list[np.ndarray] = []
    max_ik_err_mm = 0.0
    distractor_min_dist = 10.0
    grasp_site_id = model.site("grasp_site").id
    distractor_bids = [model.body(n).id for n in distractor_names]
    holesaw_bids = [model.body(n).id for n in holesaw_names]
    last_ov_rgb: np.ndarray | None = None
    done_t: float | None = None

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

            delta = np.clip(q7_cmd[:6] - q_meas[:6], -0.14, 0.14)
            q6_safe = np.clip(q_meas[:6] + delta, YAM_JOINT_MIN, YAM_JOINT_MAX)
            g_safe = float(np.clip(q7_cmd[6], 0.0, 1.0))
            for k in range(6):
                data.ctrl[k] = float(q6_safe[k])
            data.ctrl[6] = data.ctrl[7] = FINGER_MAX_Q * g_safe
            data.ctrl[8] = float(belt_speed_mps)

            for _ in range(ctrl_steps):
                mujoco.mj_step(model, data)

            p_grasp = data.site_xpos[grasp_site_id]
            for bid in distractor_bids:
                distractor_min_dist = min(distractor_min_dist, float(np.linalg.norm(p_grasp - data.xpos[bid])))

            if out_video is not None and tick % vid_stride == 0 and last_ov_rgb is not None:
                left_pane = draw_debug_overlay(last_ov_rgb, ctrl, t_sim, info)
                renderer.update_scene(data, camera="side_cam")
                right_pane = renderer.render().copy()
                in_case_cnt = sum(_is_inside_red_case(data.xpos[b]) for b in holesaw_bids)
                cv2.putText(
                    right_pane,
                    f"MuJoCo 3D Physics | belt={belt_speed_mps:.3f}m/s | in_case={in_case_cnt}/{target_count}",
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
                    break
    finally:
        renderer.close()

    holesaws_in_case = [n for n, bid in zip(holesaw_names, holesaw_bids) if _is_inside_red_case(data.xpos[bid])]
    distractors_in_case = [n for n, bid in zip(distractor_names, distractor_bids) if _is_inside_red_case(data.xpos[bid])]
    holesaw_positions = {n: np.round(data.xpos[bid], 3).tolist() for n, bid in zip(holesaw_names, holesaw_bids)}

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
    grant: Path | None = None,
    deployment_id: str | None = None,
    model_id_override: str | None = None,
    checkpoint_uri_override: str | None = None,
    semantics_path: Path | None = None,
    policy_adapter: str | None = None,
    instruction: str = DEFAULT_INSTRUCTION,
    belt_speed_mps: float = 0.095,
    target_count: int = 3,
    max_seconds: float = 34.0,
    control_hz: float | None = None,
    plan_rows: int | None = None,
    prefetch_lead_steps: int | None = None,
    no_committed_actions: bool = False,
    stream_observations: bool | None = None,
    observation_encoding: str = "jpeg",
    noise_seed: int | None = None,
    clock_mode: str = "lockstep",
    predict_delay: str | None = None,
    out_video: Path | None = None,
    video_fps: int = 15,
) -> dict[str, Any]:
    """Run closed-loop ``HolesawSimEnv`` driven by an Orchestral policy (lockstep or realtime ``SimHost``)."""
    if clock_mode not in ("lockstep", "realtime"):
        raise ValueError(f"clock_mode must be 'lockstep' or 'realtime', got {clock_mode!r}")
    if (grant is None) == (deployment_id is None):
        raise ValueError("Pass exactly one of --grant or --deployment")

    from managed_rollout import (
        DEXMAL_LEGACY_INSTRUCTION,
        declared_semantics,
        policy_family,
    )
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
    from policy_resolver import (
        PRAXIS_MAX_OBSERVED_ROWS,
        build_yam_policy_components,
        declares_tool_poses,
        dexmal_legacy_pi_joint1,
        holesaw_declared_poses,
        praxis_holesaw_bimanual,
        praxis_holesaw_recipe_bimanual,
        praxis_holesaw_single_arm,
        resolve_rollout_schedule,
    )

    if deployment_id is not None:
        stage_creds = Path.home() / ".orchestral" / "stage.json"
        if "ORC_CREDENTIALS_FILE" not in os.environ and stage_creds.is_file():
            os.environ["ORC_CREDENTIALS_FILE"] = str(stage_creds)
        os.environ.setdefault("ORCHESTRAL_BRIDGE_IPV4", "1")

    semantics = json.loads(semantics_path.read_text()) if semantics_path is not None else None
    checkpoint_uri = checkpoint_uri_override or ""
    model_id = model_id_override or ""
    detected_family = None

    if deployment_id is not None:
        from orchestral import Orchestral

        client = Orchestral()
        try:
            dep = client.deployments.get(deployment_id)
            model_id = model_id or dep.model_id or ""
            if semantics is None and callable(getattr(client._http, "post", None)):
                semantics = declared_semantics(client, dep)
            detected_family = "declared" if declares_tool_poses(semantics) else policy_family(model_id)
            checkpoint_uri = checkpoint_uri or dep.checkpoint_uri or ""
        finally:
            client._http.close()
    elif grant is not None:
        if semantics is None:
            try:
                from orchestral import ConnectGrant

                cg = ConnectGrant.from_token(Path(grant).expanduser().read_text().strip())
                grant_sem = getattr(getattr(cg, "io_spec", None), "semantics", None)
                if declares_tool_poses(grant_sem):
                    semantics = grant_sem
                if not model_id:
                    model_id = getattr(cg, "deployment_id", "") or ""
            except (OSError, ValueError):
                semantics = None
        if declares_tool_poses(semantics):
            detected_family = "declared"
        elif model_id or checkpoint_uri:
            detected_family = policy_family(model_id or checkpoint_uri)

    if (
        detected_family == "dexmal"
        and dexmal_legacy_pi_joint1(checkpoint_uri, model_id)
        and instruction == DEFAULT_INSTRUCTION
    ):
        instruction = DEXMAL_LEGACY_INSTRUCTION

    if policy_adapter is None:
        if semantics is not None and (deployment_id is None or detected_family == "declared"):
            policy_adapter = DECLARED_ADAPTER
        elif detected_family is not None:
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
    needs_timestamp = detected_family in {"isaac05", "verne"} or bool(
        isinstance(semantics, dict) and semantics.get("episode_time")
    )
    camera_map = semantics.get("camera_map") if is_declared and isinstance(semantics, dict) else None

    if grant is not None:
        host: OrchestralSessionHost = OrchestralDirectHost(
            grant=str(grant),
            instruction=instruction,
            observation_encoding="jpeg" if needs_timestamp else observation_encoding,
            policy_adapter=policy_adapter,
            allow_camera_subset=(policy_adapter != "pi05_yam_red_cap"),
            camera_map=camera_map,
        )
    else:
        assert deployment_id is not None
        eff_encoding = "jpeg" if needs_timestamp else ("h264" if observation_encoding == "jpeg" else observation_encoding)
        host = OrchestralSessionHost(
            deployment_id=deployment_id,
            instruction=instruction,
            observation_encoding=eff_encoding,
            policy_adapter=policy_adapter,
            allow_camera_subset=(policy_adapter != "pi05_yam_red_cap"),
            camera_map=camera_map,
        )

    chunks_requested = 0
    ik_truncated_chunks = 0
    ik_failures = 0
    predict_latencies_ms: list[float] = []
    realtime_metrics: dict[str, Any] | None = None
    sim_env: HolesawSimEnv | None = None

    try:
        identity = host.open()
        import rollout_loop
        from chunk_fusion import ChunkPlan
        from gripper_aperture import command_gripper_aperture
        from rollout_compare import count_grasps
        from temporal_joint_history import TemporalJointHistory

        fam = detected_family or ("declared" if is_declared else "pi05")
        declared = None
        if is_declared and declares_tool_poses(semantics):
            declared = holesaw_declared_poses(semantics, identity)

        praxis_single_arm = is_praxis and praxis_holesaw_single_arm(checkpoint_uri) and identity["state_dim"] == 8
        praxis_recipe_bi = is_praxis and praxis_holesaw_recipe_bimanual(checkpoint_uri)
        praxis_ft = praxis_single_arm or praxis_recipe_bi

        worker_supports_rtc = (not no_committed_actions) and host.supports_committed_actions()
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

        pose_actions, joint_actions, joint_conditioner, temporal_history, sem_contract = build_yam_policy_components(
            fam,
            identity,
            control_hz=hz,
            declared=declared,
            semantics=semantics,
            policy_adapter=policy_adapter,
            checkpoint_uri=checkpoint_uri,
            model_id=model_id,
            praxis_single_arm=praxis_single_arm,
            praxis_recipe_bimanual=praxis_recipe_bi,
            enable_joint_conditioner=True,
        )
        timestamp_obs = bool(sem_contract["episode_time"])
        image_fit = sem_contract["camera_fit"]
        gripper_target_kind = sem_contract["gripper_target_kind"]
        use_stream_obs = (
            (
                sem_contract["frame_stream"]
                if sem_contract["frame_stream"] is not None
                else (fam in {"longwam", "praxis1"} and not praxis_single_arm)
            )
            if stream_observations is None
            else bool(stream_observations)
        )

        cam_shapes = dict(host.session.grant.io_spec.cameras)
        crop_400 = bool(
            is_praxis
            and image_fit != "pad"
            and all((int(th), int(tw)) != (360, 640) for th, tw in cam_shapes.values())
        )
        bindings = {model_cam: ROLE_TO_RIG_CAMERA[role] for role, model_cam in identity["camera_mapping"].items()}
        action_shape = (int(identity["action_horizon"]), int(identity["action_dim"]))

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
        obs = sim_env.reset(seed=0)
        sim_start_time = float(sim_env.data.time)
        host.begin_episode()

        if clock_mode == "realtime":
            if policy_adapter == "pi05_yam_red_cap":
                raise ValueError("--clock realtime for pi05 uses rtc_rollout; pass a session-backed policy adapter")
            from launch_yaml_eval_molmoact import (
                OrchestralSimRobotEnv,
                resolve_bimanual_execution_mask,
            )
            from orchestral.realtime.faults import DelayModel, rng_for

            SimHost = _import_sim_host()
            delay_spec = DelayModel.parse(predict_delay) if predict_delay else None
            delay_rng = rng_for(0 if noise_seed is None else noise_seed, "predict_delay")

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

            wrapped_session = _SessionProxy(host.session)
            warm_cams = rollout_loop.frames_for_policy(obs["cameras"], cam_shapes, bindings, image_fit=image_fit)
            warm_hist_inputs = None
            if temporal_history is not None:
                warm_hist = TemporalJointHistory(identity["history_rows"])
                warm_hist.observe(warm_cams, obs["state"])
                warm_cams, warm_hist_inputs = warm_hist.inputs()
            _, warm_elapsed = rollout_loop.checked_chunk(
                wrapped_session,
                warm_cams,
                obs["state"].copy(),
                instruction,
                episode_start=True,
                action_shape=action_shape,
                model_label=fam,
                pose_actions=pose_actions,
                joint_actions=joint_actions,
                observation_time=0.0 if timestamp_obs else None,
                max_plan_rows=eff_plan_rows,
                history_inputs=warm_hist_inputs,
                noise_seed=noise_seed,
                predict_timeout=45.0,
                joint_conditioner=joint_conditioner,
            )
            if callable(getattr(host.session, "new_episode", None)):
                host.session.new_episode()
            chunks_requested = 0
            predict_latencies_ms.clear()

            with tempfile.TemporaryDirectory(prefix="holesaw-simhost-") as sock_dir:
                sock_path = str(Path(sock_dir) / "sim.sock")
                sim_host = SimHost(
                    sim_env,
                    first_observation=obs,
                    control_hz=hz,
                    action_dim=sim_env.action_dim,
                    hold_action=lambda last: sim_env.realtime_hold_action(last, sim_env.action_dim),
                    max_ticks=sim_env.max_steps,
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
                            joint_actions=joint_actions,
                            timestamp_observations=timestamp_obs,
                            max_plan_rows=eff_plan_rows,
                            temporal_history=temporal_history,
                            chunk_fusion=schedule.chunk_fusion,
                            fusion_rows=schedule.fusion_rows,
                            hold_gripper_rows=schedule.hold_gripper_rows,
                            committed_actions=use_committed,
                            stream_observations=use_stream_obs,
                            max_observed_rows=PRAXIS_MAX_OBSERVED_ROWS if is_praxis else None,
                            noise_seed=noise_seed,
                            predict_timeout=15.0,
                            max_prediction_failures=3,
                            command_substeps=1,
                            initial_call_ms=warm_elapsed * 1000.0,
                            image_fit=image_fit,
                            joint_conditioner=joint_conditioner,
                            gripper_target_kind=gripper_target_kind,
                        )
                    except KeyboardInterrupt:
                        pass
                finally:
                    robot_env.close()
                    realtime_metrics = sim_host.stop()
        else:
            refill_threshold = lead if (use_committed or is_declared) else min(lead, 2)
            chunk_plan = (
                None
                if policy_adapter == "pi05_yam_red_cap"
                else ChunkPlan(
                    schedule.chunk_fusion,
                    blend_rows=schedule.fusion_rows,
                    hold_gripper_rows=schedule.hold_gripper_rows,
                )
            )
            queued: list[np.ndarray] = []
            queued_raw: list[np.ndarray] = []
            observed_since_predict = 0

            for _tick in range(sim_env.max_steps):
                t_sim = float(sim_env.data.time)
                q_meas = obs["state"]

                if temporal_history is not None:
                    formatted_tick = rollout_loop.frames_for_policy(
                        obs["cameras"], cam_shapes, bindings, image_fit=image_fit
                    )
                    temporal_history.observe(formatted_tick, q_meas)

                queued_len = len(chunk_plan) if chunk_plan is not None else len(queued)
                if queued_len <= refill_threshold:
                    chunks_requested += 1
                    if policy_adapter == "pi05_yam_red_cap":
                        images_by_role = {
                            role: obs["cameras"][ROLE_TO_RIG_CAMERA[role]] for role in identity["camera_mapping"]
                        }
                        kept_prefix = (
                            np.asarray(queued_raw, dtype=np.float32) if (use_committed and len(queued_raw) > 0) else None
                        )
                        t_req = time.monotonic()
                        pred = host.act(
                            images_by_role,
                            q_meas,
                            instruction=instruction,
                            noise_seed=noise_seed,
                            committed_actions=kept_prefix,
                        )
                        predict_latencies_ms.append((time.monotonic() - t_req) * 1000.0)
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
                        policy_cams = rollout_loop.frames_for_policy(
                            obs["cameras"], cam_shapes, bindings, image_fit=image_fit
                        )
                        history_inputs = None
                        if temporal_history is not None:
                            policy_cams, history_inputs = temporal_history.inputs()
                        kept_prefix = chunk_plan.committed_actions() if (use_committed and len(chunk_plan) > 0) else None
                        req_slot = chunk_plan.slot
                        call_timeout = 45.0 if chunks_requested <= 2 else 15.0
                        for _attempt in range(3 if chunks_requested <= 2 else 1):
                            try:
                                solved_chunk, elapsed_s = rollout_loop.checked_chunk(
                                    host.session,
                                    policy_cams,
                                    q_meas.copy(),
                                    instruction,
                                    episode_start=(chunks_requested == 1),
                                    action_shape=action_shape,
                                    model_label=fam,
                                    pose_actions=pose_actions,
                                    joint_actions=joint_actions,
                                    observation_time=(t_sim - sim_start_time) if timestamp_obs else None,
                                    max_plan_rows=eff_plan_rows,
                                    history_inputs=history_inputs,
                                    prediction_id=chunks_requested,
                                    committed_actions=kept_prefix,
                                    noise_seed=noise_seed,
                                    predict_timeout=call_timeout,
                                    joint_conditioner=joint_conditioner,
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
                elif use_stream_obs and chunk_plan is not None and (
                    not is_praxis or observed_since_predict < PRAXIS_MAX_OBSERVED_ROWS
                ):
                    obs_cams = rollout_loop.frames_for_policy(
                        obs["cameras"], cam_shapes, bindings, image_fit=image_fit
                    )
                    rollout_loop.observe(
                        host.session,
                        obs_cams,
                        q_meas.copy(),
                        instruction,
                        pose_actions=pose_actions,
                        joint_actions=joint_actions,
                    )
                    observed_since_predict += 1

                if chunk_plan is not None:
                    q7_cmd = chunk_plan.pop()[1] if len(chunk_plan) else q_meas
                else:
                    if queued_raw:
                        queued_raw.pop(0)
                    q7_cmd = queued.pop(0) if queued else q_meas

                g_cmd = float(
                    np.clip(command_gripper_aperture(q7_cmd[6], fam, target_kind=gripper_target_kind), 0.0, 1.0)
                )
                cmd_row = np.r_[q7_cmd[:6], g_cmd].astype(np.float32)
                if joint_conditioner is not None:
                    cmd_row = joint_conditioner.guard_step(cmd_row, q_meas)
                    g_cmd = float(cmd_row[6])
                if temporal_history is not None:
                    delta = np.clip(cmd_row[:6] - q_meas[:6], -0.5, 0.5)
                    q6_safe = np.clip(q_meas[:6] + delta, YAM_JOINT_MIN, YAM_JOINT_MAX)
                    temporal_history.commanded(np.r_[q6_safe, g_cmd].astype(np.float32))

                obs, settled, _succ, _diag = sim_env.step_chunk(cmd_row[None], 1)
                if settled:
                    break
    finally:
        if sim_env is not None:
            sim_env.close()
        host.close()

    assert sim_env is not None
    diag = sim_env.success_diagnostics
    q_arr = np.asarray(sim_env.q_history)
    holesaws_in_case = diag["physical_holesaws_in_case"]
    distractors_in_case = diag["physical_distractors_in_case"]

    return {
        "family": fam,
        "policy_adapter": policy_adapter,
        "control_hz": hz,
        "committed_actions": use_committed,
        "lead_steps": lead,
        "sim_time_s": diag["sim_time_s"],
        "chunks_requested": chunks_requested,
        "median_predict_ms": round(float(np.median(predict_latencies_ms)), 1) if predict_latencies_ms else None,
        "ik_truncated_chunks": ik_truncated_chunks,
        "ik_failures": ik_failures,
        "grasps": int(count_grasps(q_arr[:, 6])) if len(q_arr) else 0,
        "max_reach_x_m": diag["max_reach_x_m"],
        "min_belt_z_m": diag["min_belt_z_m"],
        "saw_min_dist_m": diag["saw_min_dist_m"],
        "q_min": np.round(q_arr.min(axis=0), 3).tolist() if len(q_arr) else [],
        "q_max": np.round(q_arr.max(axis=0), 3).tolist() if len(q_arr) else [],
        "physical_holesaws_in_case": holesaws_in_case,
        "physical_holesaws_count": diag["physical_holesaws_count"],
        "physical_distractors_in_case": distractors_in_case,
        "distractor_min_clearance_m": diag["distractor_min_clearance_m"],
        "holesaw_final_positions": diag["holesaw_final_positions"],
        "realtime": realtime_metrics,
        "success": len(holesaws_in_case) >= target_count and len(distractors_in_case) == 0,
        "out_video": diag["out_video"],
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Closed-loop MuJoCo sim evaluation of Holesaw controller or Orchestral policy"
    )
    p.add_argument("--belt-speed", type=float, default=0.095, help="Conveyor belt speed in m/s")
    p.add_argument("--target-count", type=int, default=3, help="Number of hole saws to catch and place")
    p.add_argument("--cam-hz", type=float, default=30.0, help="Simulated overhead camera FPS (30 or 60)")
    p.add_argument("--max-seconds", type=float, default=34.0)
    p.add_argument("--out-video", type=Path, default=None)
    p.add_argument("--grant", type=Path, default=None, help="Local Orchestral Worker Grant file")
    p.add_argument("--deployment", type=str, default=None, help="Managed Orchestral Deployment ID")
    p.add_argument("--model-id", type=str, default=None, help="Model ID hint when using --grant")
    p.add_argument("--checkpoint-uri", type=str, default=None, help="Checkpoint URI hint when using --grant")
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
            model_id_override=args.model_id,
            checkpoint_uri_override=args.checkpoint_uri,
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

__all__ = [
    "BELT_CENTER_X",
    "BELT_HALF_WIDTH",
    "BELT_TOP_Z",
    "CASE_CENTER_X",
    "CASE_CENTER_Y",
    "FINGER_MAX_Q",
    "POLICY_CASE_CENTER_Y",
    "POLICY_HOME_Q7",
    "_import_sim_host",
    "_is_inside_red_case",
    "build_holesaw_sim_model",
    "calibrate_sim_camera",
    "main",
    "run_policy_simulation",
    "run_simulation",
]
