"""Unified declarative contract and schedule resolver for YAM live and simulated rollouts.

Every tool-pose checkpoint is driven through ``DeclaredToolPoses`` and every joint-space checkpoint
is driven through ``orchestral.client.robot_actions.JointActions`` (``DeclaredJointActions``).
Checkpoints that do not yet carry ``io_spec.semantics`` on the wire resolve onto the bundled JSON
declarations in ``configs/semantics/``, while control schedules derive purely from ``(control_hz,
action_horizon, action_space, committed_actions)`` rather than per-family lookup tables.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CONFIGS_DIR = Path(__file__).with_name("configs")
SEMANTICS_DIR = CONFIGS_DIR / "semantics"
YAM_URDF_PATH = CONFIGS_DIR / "yam_holesaw_kinematics.urdf"
YAM_JOINTS = [f"joint{i}" for i in range(1, 7)]

ISAAC_PARKED_RIGHT_ARM = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
ISAAC_BIMANUAL_CONTROL_HZ = 30
PRAXIS_COLD_START_ROWS = 21
PRAXIS_MAX_OBSERVED_ROWS = 19

#: Physical mount translation of the working YAM arm in the swapped-slot bimanual Praxis Holesaw rig.
HOLESAW_SWAPPED_BIMANUAL_MOUNT = (0.29985, -0.30516, 0.30165)

#: Cell-level joint and forward-sector bounds for the left YAM arm on the bimanual Holesaw conveyor rig.
HOLESAW_LEFT_JOINT_BOUNDS = {"joint1": (-0.80, 0.72)}
HOLESAW_LEFT_WORKSPACE_BOUNDS = {
    "azimuth_bounds": (-0.75, 0.68),
    "min_x_ramp": ((0.18, 0.044), (0.28, 0.130)),
    "max_z": 0.44,
}

CONTROL_HZ_30_FAMILIES = frozenset({"flux3-action", "longwam", "rho", "aw0", "fastwam"})
PARKED_RIGHT_ARM_FAMILIES = frozenset({"isaac05", "aw0"})
TOOL_POSE_FAMILIES = frozenset({"praxis1", "verne", "rho"})
LETTERBOX_CAMERA_FAMILIES = frozenset({"rho"})

DEXMAL_LEGACY_PI_MARKERS = (
    "orchestrallabs/dexmal-dw05-yam-holesaw-two-camera",
    "dm05-holesaw-step002000",
)

PRAXIS_HOLESAW_BIMANUAL_CHECKPOINT = (
    "file:///cache/private-checkpoints/praxis1-yam-holesaw-15hz-full-step001155"
)
PRAXIS_HOLESAW_RECIPE_BIMANUAL_REPO = "hf://orchestrallabs/praxis1-yam-holesaw-conveyor-lora"
PRAXIS_HOLESAW_SINGLE_ARM_REPO = "hf://orchestrallabs/praxis-1-holesaw-single-arm"


def praxis_holesaw_bimanual(checkpoint_uri: str | None) -> bool:
    return (checkpoint_uri or "") == PRAXIS_HOLESAW_BIMANUAL_CHECKPOINT


def praxis_holesaw_recipe_bimanual(checkpoint_uri: str | None) -> bool:
    return (checkpoint_uri or "").split("@", 1)[0] == PRAXIS_HOLESAW_RECIPE_BIMANUAL_REPO


def praxis_holesaw_single_arm(checkpoint_uri: str | None) -> bool:
    return (checkpoint_uri or "").split("@", 1)[0] == PRAXIS_HOLESAW_SINGLE_ARM_REPO


def dexmal_legacy_pi_joint1(checkpoint_uri: str | None, model_id: str = "") -> bool:
    """True for Nov-21 Holesaw v1 Dexmal checkpoints trained before the left YAM waist was re-homed by -pi."""
    ref = ((checkpoint_uri or "") + " " + (model_id or "")).lower()
    return any(marker in ref for marker in DEXMAL_LEGACY_PI_MARKERS)


def declares_tool_poses(semantics: Any) -> bool:
    return isinstance(semantics, Mapping) and any(
        isinstance(seg, Mapping) and seg.get("kind") in ("tool_position", "tool_rotation")
        for seg in semantics.get("action", ())
    )


def list_semantics_presets() -> dict[str, dict[str, Any]]:
    presets: dict[str, dict[str, Any]] = {}
    if SEMANTICS_DIR.is_dir():
        for path in sorted(SEMANTICS_DIR.glob("*.json")):
            presets[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    for extra_name, extra_file in (
        ("flux3_ee50", CONFIGS_DIR / "flux3_ee50_semantics.json"),
        ("verne_holesaw", CONFIGS_DIR / "verne_holesaw_semantics.json"),
    ):
        if extra_file.is_file():
            presets[extra_name] = json.loads(extra_file.read_text(encoding="utf-8"))
    return presets


def default_chunk_fusion(committed: bool) -> str:
    """RTC runs splice; non-RTC fallback runs crossfade across all families."""
    return "splice" if committed else "crossfade"


def conveyor_plan_rows(
    control_hz: float,
    horizon: int,
    *,
    is_tool_pose: bool = False,
    praxis_cold_start: bool = False,
) -> int:
    """Execution window derived from ``(control_hz, horizon, is_tool_pose)``."""
    if praxis_cold_start:
        return min(PRAXIS_COLD_START_ROWS, horizon)
    if is_tool_pose:
        if control_hz >= 25:
            return min(max(6, round(0.80 * control_hz)), horizon)
        if horizon <= 16:
            return min(max(4, round(0.27 * control_hz)), horizon)
        return horizon
    if control_hz >= 25:
        return min(max(6, round(0.67 * control_hz)), horizon)
    window_s = 0.53 if horizon <= 16 else 0.80
    return min(max(4, round(window_s * control_hz)), horizon)


def holesaw_declared_poses(
    semantics: dict[str, Any],
    identity: Mapping[str, Any],
    *,
    group: str | None = None,
    base_translation: tuple[float, float, float] | list[float] | None = None,
    enforce_cell_bounds: bool = True,
    gripper_tolerance: float = 0.35,
):
    """Build ``DeclaredToolPoses`` configured with shared conveyor SE(3) conditioning."""
    from declared_tool_poses import DeclaredToolPoses
    from tool_pose_actions import ConveyorToolPoseMixin

    rate = float(semantics.get("control_rate_hz") or 15.0)
    if enforce_cell_bounds:
        return DeclaredToolPoses(
            semantics,
            state_dim=int(identity["state_dim"]),
            action_shape=(int(identity["action_horizon"]), int(identity["action_dim"])),
            descriptions=[CONFIGS_DIR],
            group=group or semantics.get("group", "single"),
            joint_names=YAM_JOINTS,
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
            grasp_close_z_ceiling=ConveyorToolPoseMixin.grasp_close_z_ceiling,
            joint_bounds=HOLESAW_LEFT_JOINT_BOUNDS,
            workspace_bounds=HOLESAW_LEFT_WORKSPACE_BOUNDS,
            base_translation=base_translation,
            gripper_tolerance=gripper_tolerance,
        )

    max_step = 0.20 if rate <= 20.0 else ConveyorToolPoseMixin.step_floor_rad
    return DeclaredToolPoses(
        semantics,
        state_dim=int(identity["state_dim"]),
        action_shape=(int(identity["action_horizon"]), int(identity["action_dim"])),
        descriptions=[CONFIGS_DIR],
        group=group or semantics.get("group", "single"),
        joint_names=YAM_JOINTS,
        max_joint_step_rad=max_step,
        first_row_max_step_rad=ConveyorToolPoseMixin.first_row_max_step_rad,
        accept_norm=10.0,
        sub_stop_accept_norm=80.0,
        position_tolerance=0.0005,
        rotation_tolerance=0.02,
        step_regularization=ConveyorToolPoseMixin.step_regularization,
        rotation_smooth_passes=1,
        pose_smooth_passes=ConveyorToolPoseMixin.pose_smooth_passes,
        joint_smooth_passes=ConveyorToolPoseMixin.joint_smooth_passes,
        grasp_close_dwell_s=ConveyorToolPoseMixin.grasp_close_dwell_s,
        grasp_close_z_ceiling=ConveyorToolPoseMixin.grasp_close_z_ceiling,
        base_translation=base_translation,
        gripper_tolerance=gripper_tolerance,
    )


class DeclaredJointActions:
    """7-DoF YAM joint adapter backed by ``orchestral.client.robot_actions.JointActions``."""

    def __init__(
        self,
        semantics: dict[str, Any],
        *,
        state_dim: int,
        action_shape: tuple[int, int],
        group: str | None = None,
        gripper_tolerance: float = 1e6,
    ) -> None:
        from orchestral import IOSpec
        from orchestral.client.robot_actions import JointActions

        spec = IOSpec(cameras={}, state_dim=int(state_dim), action_shape=(int(action_shape[0]), int(action_shape[1])))
        self.inner = JointActions(
            spec,
            semantics=semantics,
            group=group,
            gripper_open=1.0,
            gripper_closed=0.0,
            gripper_tolerance=gripper_tolerance,
        )
        self.control_rate_hz = float(self.inner.semantics.control_rate_hz)
        self.camera_fit = str(self.inner.semantics.camera_fit or "stretch")
        self.episode_time = bool(self.inner.semantics.episode_time)
        self.frame_stream = self.inner.semantics.frame_stream
        self.gripper_target_kind = str(self.inner.gripper_target_kind)
        self.horizon = int(action_shape[0])

    def state(self, joint_state: Any) -> np.ndarray:
        arr = np.asarray(joint_state, dtype=np.float32)
        return self.inner.state(arr[:6], float(arr[6]))

    def committed(self, queued_joints: Any, query_joint_state: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(conditioned_prefix, executed_model_prefix)`` for worker prefix checking."""
        q = np.asarray(queued_joints, dtype=np.float32)
        s = np.asarray(query_joint_state, dtype=np.float32)
        conditioned = self.inner.committed(q[:, :6], q[:, 6], s[:6])
        executed = conditioned.copy()
        col = 0
        for seg in self.inner.semantics.action:
            if seg.group == self.inner.group and seg.kind == "gripper" and seg.committed_range is not None:
                executed[:, col] = self.inner._gripper(q[:, 6], seg, to_robot=False)
            col += seg.width
        return conditioned, executed

    def actions(self, rows: Any, query_joint_state: Any) -> np.ndarray:
        s = np.asarray(query_joint_state, dtype=np.float32)
        j_targets, g_targets = self.inner.targets(rows, s[:6])
        if g_targets is None:
            g_targets = np.full(len(j_targets), float(np.clip(s[6], 0.0, 1.0)), dtype=np.float32)
        return np.column_stack((j_targets, g_targets)).astype(np.float32)


def resolve_default_semantics(
    family: str,
    identity: Mapping[str, Any],
    *,
    control_hz: float | None = None,
    policy_adapter: str | None = None,
    checkpoint_uri: str = "",
    model_id: str = "",
    praxis_single_arm: bool = False,
    praxis_recipe_bimanual: bool = False,
    joint1_offset_override: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve an undeclared deployment onto its bundled ``configs/semantics/yam_*.json`` preset."""
    from orchestral_session_bridge import PRAXIS_HOLESAW_BIMANUAL

    presets = list_semantics_presets()
    state_dim = int(identity["state_dim"])
    action_dim = int(identity["action_dim"])

    if family == "rho":
        sem = dict(presets["yam_rho"])
        meta: dict[str, Any] = {"group": "single", "gripper_tolerance": 1e6}
    elif family == "verne":
        sem = dict(presets["yam_verne_15hz"])
        meta = {"group": "single", "gripper_tolerance": 0.0}
    elif family == "praxis1":
        is_recipe_bi = praxis_recipe_bimanual or praxis_holesaw_recipe_bimanual(checkpoint_uri)
        is_swapped_bi = policy_adapter == PRAXIS_HOLESAW_BIMANUAL or (state_dim == 16 and not is_recipe_bi)
        if is_recipe_bi:
            sem = dict(presets["yam_praxis1_recipe_bimanual"])
            meta = {"group": "left", "gripper_tolerance": 0.0}
        elif is_swapped_bi:
            sem = dict(presets["yam_praxis1_swapped_bimanual"])
            meta = {
                "group": "right",
                "base_translation": HOLESAW_SWAPPED_BIMANUAL_MOUNT,
                "gripper_tolerance": 0.0,
            }
        else:
            sem = dict(presets["yam_praxis1_single_arm"])
            meta = {"group": "single", "gripper_tolerance": 0.0}
            if praxis_single_arm or praxis_holesaw_single_arm(checkpoint_uri):
                sem["frame_stream"] = False
    elif (state_dim, action_dim) == (14, 14) and family in PARKED_RIGHT_ARM_FAMILIES:
        sem = dict(presets["yam_parked_right_14d_30hz"])
        if family == "isaac05":
            sem["episode_time"] = True
        meta = {"group": "left", "gripper_tolerance": 1e6}
    elif family == "gr00t":
        sem = dict(presets["yam_gr00t"])
        meta = {"group": "single", "gripper_tolerance": 0.05}
    elif family == "dw05":
        sem = dict(presets["yam_dw05"])
        meta = {"group": "single", "gripper_tolerance": 1e6}
    elif (joint1_offset_override and abs(joint1_offset_override) > 1e-9) or (
        family == "dexmal" and dexmal_legacy_pi_joint1(checkpoint_uri, model_id)
    ):
        sem = json.loads(json.dumps(presets["yam_dexmal_legacy_pi"]))
        if joint1_offset_override is not None:
            for seg_list in (sem["state"], sem["action"]):
                seg_list[0]["offset"] = [float(joint1_offset_override), 0.0, 0.0, 0.0, 0.0, 0.0]
        meta = {"group": "single", "gripper_tolerance": 1e6}
    else:
        preset_key = "yam_single_joints_30hz" if family in CONTROL_HZ_30_FAMILIES else "yam_single_joints_15hz"
        sem = dict(presets[preset_key])
        if family == "isaac05":
            sem["episode_time"] = True
        if family == "longwam":
            sem["frame_stream"] = True
        meta = {"group": "single", "gripper_tolerance": 1e6}

    if control_hz is not None:
        sem = {**sem, "control_rate_hz": float(control_hz)}
    return sem, meta


def extract_semantics_contract(
    semantics: Mapping[str, Any] | None,
    *,
    declared: Any = None,
    family: str,
    checkpoint_uri: str = "",
    model_id: str = "",
) -> dict[str, Any]:
    """Extract contract facts from ``io_spec.semantics`` with fallback to family defaults."""
    sem_rate: float | None = None
    camera_fit: str | None = None
    episode_time: bool | None = None
    frame_stream: bool | None = None
    joint1_offset: float | None = None
    gripper_target_kind: str | None = None
    committed_gripper_range: tuple[float, float] | None = None

    if declared is not None:
        sem_rate = float(declared.control_rate_hz)
        camera_fit = getattr(declared, "camera_fit", "stretch")
        episode_time = bool(declared.episode_time)
        frame_stream = getattr(declared, "frame_stream", None)
        gripper_target_kind = getattr(declared, "gripper_target_kind", "command")

    if isinstance(semantics, Mapping):
        if sem_rate is None and isinstance(semantics.get("control_rate_hz"), (int, float)):
            sem_rate = float(semantics["control_rate_hz"])
        if camera_fit is None and semantics.get("camera_fit") in ("stretch", "pad"):
            camera_fit = str(semantics["camera_fit"])
        if episode_time is None and isinstance(semantics.get("episode_time"), bool):
            episode_time = bool(semantics["episode_time"])
        if isinstance(semantics.get("frame_stream"), bool):
            frame_stream = bool(semantics["frame_stream"])
        for seg in semantics.get("action", ()):
            if not isinstance(seg, Mapping):
                continue
            if seg.get("kind") == "joint_position" and isinstance(seg.get("offset"), (list, tuple)) and seg["offset"]:
                joint1_offset = float(seg["offset"][0])
            if seg.get("kind") == "gripper":
                if gripper_target_kind is None and seg.get("target_kind") in ("command", "stalled_aperture"):
                    gripper_target_kind = str(seg["target_kind"])
                cr = seg.get("committed_range")
                if isinstance(cr, (list, tuple)) and len(cr) == 2:
                    committed_gripper_range = (float(cr[0]), float(cr[1]))

    if camera_fit is None:
        camera_fit = "pad" if family in LETTERBOX_CAMERA_FAMILIES else "stretch"
    if episode_time is None:
        episode_time = family in {"verne", "isaac05"}
    if joint1_offset is None:
        joint1_offset = (
            float(np.pi) if family == "dexmal" and dexmal_legacy_pi_joint1(checkpoint_uri, model_id) else 0.0
        )
    if gripper_target_kind is None:
        gripper_target_kind = "stalled_aperture" if family == "dw05" else "command"

    return {
        "control_rate_hz": sem_rate,
        "camera_fit": camera_fit,
        "episode_time": episode_time,
        "frame_stream": frame_stream,
        "joint1_offset": joint1_offset,
        "gripper_target_kind": gripper_target_kind,
        "committed_gripper_range": committed_gripper_range,
    }


@dataclass(frozen=True)
class RolloutSchedule:
    control_hz: float
    committed_actions: bool
    chunk_fusion: str
    fusion_rows: int
    hold_gripper_rows: int
    plan_rows: int
    lead_steps: int


def resolve_rollout_schedule(
    family: str,
    identity: Mapping[str, Any],
    *,
    declared: Any = None,
    semantics: Mapping[str, Any] | None = None,
    control_hz: float | None = None,
    committed_actions: bool | None = None,
    no_committed_actions: bool = False,
    chunk_fusion: str | None = None,
    fusion_rows: int | None = None,
    plan_rows: int | None = None,
    prefetch_lead_steps: int | None = None,
    praxis_holesaw_ft: bool = False,
    policy_adapter: str | None = None,
) -> RolloutSchedule:
    """Resolve control rate, RTC / fusion mode, plan window, and initial prefetch lead from rate & horizon."""
    horizon = int(identity["action_horizon"])
    bimanual_layout = (
        family in PARKED_RIGHT_ARM_FAMILIES
        and (int(identity["state_dim"]), int(identity["action_dim"])) == (14, 14)
    )
    is_tool_pose = declared is not None or declares_tool_poses(semantics) or family in TOOL_POSE_FAMILIES
    sem_info = extract_semantics_contract(semantics, declared=declared, family=family)

    hz = float(
        control_hz
        if control_hz is not None
        else sem_info["control_rate_hz"]
        if sem_info["control_rate_hz"] is not None
        else ISAAC_BIMANUAL_CONTROL_HZ
        if (bimanual_layout and family == "isaac05")
        else 30.0
        if family in CONTROL_HZ_30_FAMILIES
        else 15.0
    )

    if no_committed_actions:
        eff_committed = False
    elif committed_actions is not None and family == "declared":
        eff_committed = bool(committed_actions)
    else:
        eff_committed = True

    eff_fusion = chunk_fusion if chunk_fusion is not None else default_chunk_fusion(eff_committed)
    eff_fusion_rows = (
        int(fusion_rows)
        if fusion_rows is not None
        else 4
        if eff_committed
        else max(3, round(0.20 * hz))
    )
    hold_grip = 0 if (eff_committed or family == "declared") else max(3, round(0.20 * hz))

    if plan_rows is not None:
        eff_plan_rows = int(plan_rows)
    elif declared is not None and family == "declared":
        eff_plan_rows = (
            horizon
            if eff_fusion == "splice"
            else min(horizon, max(6, round(0.93 * hz)))
        )
    else:
        eff_plan_rows = conveyor_plan_rows(
            hz,
            horizon,
            is_tool_pose=is_tool_pose,
            praxis_cold_start=praxis_holesaw_ft,
        )

    if prefetch_lead_steps is not None:
        eff_lead = int(prefetch_lead_steps)
    elif declared is not None and family == "declared":
        lead_sec = 0.5 if eff_fusion != "splice" else 0.6
        eff_lead = min(math.ceil(lead_sec * hz), eff_plan_rows - 1)
    elif policy_adapter == "pi05_yam_red_cap":
        eff_lead = min(2, eff_plan_rows - 1) if eff_committed else 0
    elif is_tool_pose:
        raw_lead = 1 if eff_plan_rows <= 4 else max(1, round((0.30 if hz >= 25 else 0.40) * hz))
        eff_lead = min(raw_lead, eff_plan_rows - 1)
    else:
        has_history = "history_rows" in identity
        lead_s = 0.24 if has_history else (0.13 if eff_plan_rows <= 8 else 0.20)
        eff_lead = min(max(2, round(lead_s * hz)), eff_plan_rows - 1)

    return RolloutSchedule(
        control_hz=hz,
        committed_actions=eff_committed,
        chunk_fusion=eff_fusion,
        fusion_rows=eff_fusion_rows,
        hold_gripper_rows=hold_grip,
        plan_rows=eff_plan_rows,
        lead_steps=eff_lead,
    )


def build_yam_policy_components(
    family: str,
    identity: Mapping[str, Any],
    *,
    control_hz: float,
    declared: Any = None,
    semantics: dict[str, Any] | None = None,
    policy_adapter: str | None = None,
    checkpoint_uri: str = "",
    model_id: str = "",
    praxis_single_arm: bool = False,
    praxis_recipe_bimanual: bool = False,
    joint1_offset: float | None = None,
    enable_joint_conditioner: bool = True,
) -> tuple[Any, DeclaredJointActions | None, Any, Any, dict[str, Any]]:
    """Build ``(pose_actions, joint_actions, joint_conditioner, temporal_history, semantics_contract)``."""
    temporal_history = None
    if "history_rows" in identity:
        from temporal_joint_history import TemporalJointHistory

        temporal_history = TemporalJointHistory(identity["history_rows"])

    pose_actions = declared
    joint_actions: DeclaredJointActions | None = None
    eff_semantics: dict[str, Any] | None = dict(semantics) if isinstance(semantics, Mapping) else None

    if pose_actions is None and policy_adapter != "pi05_yam_red_cap":
        if eff_semantics is not None and declares_tool_poses(eff_semantics):
            pose_actions = holesaw_declared_poses(eff_semantics, identity)
        else:
            preset_sem, meta = resolve_default_semantics(
                family,
                identity,
                control_hz=control_hz,
                policy_adapter=policy_adapter,
                checkpoint_uri=checkpoint_uri,
                model_id=model_id,
                praxis_single_arm=praxis_single_arm,
                praxis_recipe_bimanual=praxis_recipe_bimanual,
                joint1_offset_override=joint1_offset,
            )
            use_sem = eff_semantics if eff_semantics is not None else preset_sem
            if declares_tool_poses(use_sem):
                pose_actions = holesaw_declared_poses(
                    use_sem,
                    identity,
                    group=meta.get("group"),
                    base_translation=meta.get("base_translation"),
                    enforce_cell_bounds=False,
                    gripper_tolerance=float(meta.get("gripper_tolerance", 0.0)),
                )
            else:
                joint_actions = DeclaredJointActions(
                    use_sem,
                    state_dim=int(identity["state_dim"]),
                    action_shape=(int(identity["action_horizon"]), int(identity["action_dim"])),
                    group=meta.get("group"),
                    gripper_tolerance=float(meta.get("gripper_tolerance", 1e6)),
                )
            eff_semantics = use_sem

    sem_contract = extract_semantics_contract(
        eff_semantics,
        declared=pose_actions if pose_actions is not None else joint_actions,
        family=family,
        checkpoint_uri=checkpoint_uri,
        model_id=model_id,
    )

    joint_conditioner = None
    if enable_joint_conditioner:
        from committed_range import ConveyorJointConditioner

        max_j1 = 0.02 if abs(float(sem_contract["joint1_offset"])) > 1e-3 else None
        joint_conditioner = ConveyorJointConditioner(
            model_path=YAM_URDF_PATH,
            control_hz=control_hz,
            max_joint1=max_j1,
        )

    return pose_actions, joint_actions, joint_conditioner, temporal_history, sem_contract
