"""Unified declarative contract and schedule resolver for YAM live and simulated rollouts.

Consolidates policy adapter selection, ``io_spec.semantics`` extraction, conveyor horizon/lead
scheduling, and kinematics/conditioner construction in one module shared by ``managed_rollout.py``
and ``holesaw_sim_eval.py``.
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
ISAAC_BIMANUAL_PLAN_ROWS = 20
PRAXIS_COLD_START_ROWS = 21
PRAXIS_MAX_OBSERVED_ROWS = 19

# Every Orchestral worker plugin now supports committed actions (RTC).
COMMITTED_ACTIONS_DEFAULT_OFF: frozenset[str] = frozenset()

CONTROL_HZ_30_FAMILIES = frozenset({"flux3-action", "longwam", "rho", "aw0", "fastwam"})
PARKED_RIGHT_ARM_FAMILIES = frozenset({"isaac05", "aw0"})
TOOL_POSE_FAMILIES = frozenset({"praxis1", "verne", "rho"})
LETTERBOX_CAMERA_FAMILIES = frozenset({"rho"})

CHUNK_FUSION_DEFAULTS = {"dw05": "crossfade", "rho": "crossfade"}
HOLD_GRIPPER_ROWS = {
    "dw05": 4,
    "dexmal": 4,
    "fastwam": 4,
    "praxis1": 3,
    "gr00t": 3,
    "molmoact2": 3,
    "rho": 6,
    "aw0": 6,
    "longwam": 6,
}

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


def default_chunk_fusion(family: str, committed: bool) -> str:
    return "splice" if committed else CHUNK_FUSION_DEFAULTS.get(family, "splice")


def conveyor_plan_rows(
    family: str,
    control_hz: float,
    horizon: int,
    *,
    praxis_cold_start: bool = False,
    bimanual_isaac: bool = False,
) -> int:
    if family == "verne":
        return min(4, horizon)
    if family in {"gr00t", "molmoact2", "pi05"}:
        return min(8, horizon)
    if family == "fastwam":
        return min(26, horizon)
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


def extract_semantics_contract(
    semantics: Mapping[str, Any] | None,
    *,
    declared: Any = None,
    family: str,
    checkpoint_uri: str = "",
    model_id: str = "",
) -> dict[str, Any]:
    """Extract contract facts from ``io_spec.semantics`` with fallback to legacy family defaults."""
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
        frame_stream = bool(declared.frame_stream)
        gripper_target_kind = getattr(declared, "gripper_target_kind", "command")

    if isinstance(semantics, Mapping):
        if sem_rate is None and isinstance(semantics.get("control_rate_hz"), (int, float)):
            sem_rate = float(semantics["control_rate_hz"])
        if camera_fit is None and semantics.get("camera_fit") in ("stretch", "pad"):
            camera_fit = str(semantics["camera_fit"])
        if episode_time is None and isinstance(semantics.get("episode_time"), bool):
            episode_time = bool(semantics["episode_time"])
        if frame_stream is None and isinstance(semantics.get("frame_stream"), bool):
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
    """Resolve control rate, RTC / fusion mode, plan window, and initial prefetch lead."""
    horizon = int(identity["action_horizon"])
    bimanual_layout = (
        family in PARKED_RIGHT_ARM_FAMILIES
        and (int(identity["state_dim"]), int(identity["action_dim"])) == (14, 14)
    )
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
        eff_committed = (family not in COMMITTED_ACTIONS_DEFAULT_OFF) or bool(committed_actions)

    if chunk_fusion is not None:
        eff_fusion = chunk_fusion
    elif eff_committed:
        eff_fusion = "splice"
    elif no_committed_actions or declared is not None or family == "declared" or praxis_holesaw_ft:
        eff_fusion = "crossfade"
    else:
        eff_fusion = default_chunk_fusion(family, eff_committed)

    if fusion_rows is not None:
        eff_fusion_rows = int(fusion_rows)
    elif eff_committed:
        eff_fusion_rows = 4
    elif declared is not None or family == "declared":
        eff_fusion_rows = 6
    elif praxis_holesaw_ft:
        eff_fusion_rows = 5
    else:
        eff_fusion_rows = max(3, round(0.20 * hz))

    hold_grip = HOLD_GRIPPER_ROWS.get(family, round(0.20 * hz) if not eff_committed else 0)
    if family == "declared":
        hold_grip = HOLD_GRIPPER_ROWS.get("declared", 0)

    if plan_rows is not None:
        eff_plan_rows = int(plan_rows)
    elif declared is not None:
        eff_plan_rows = (
            horizon
            if eff_fusion == "splice"
            else min(horizon, max(6, round(0.93 * hz)))
        )
    else:
        eff_plan_rows = conveyor_plan_rows(
            family,
            hz,
            horizon,
            praxis_cold_start=praxis_holesaw_ft,
            bimanual_isaac=bimanual_layout,
        )

    if prefetch_lead_steps is not None:
        eff_lead = int(prefetch_lead_steps)
    elif declared is not None:
        lead_sec = 0.5 if eff_fusion != "splice" else 0.6
        eff_lead = min(math.ceil(lead_sec * hz), eff_plan_rows - 1)
    elif policy_adapter == "pi05_yam_red_cap":
        eff_lead = min(2, eff_plan_rows - 1) if eff_committed else 0
    else:
        default_lead = {
            "verne": 1,
            "gr00t": 2,
            "molmoact2": 2,
            "flux3-action": 4,
            "longwam": 6,
            "rho": 9,
            "aw0": 7,
            "dw05": 4 if not eff_committed else 3,
            "praxis1": 6,
            "fastwam": 4,
            "dreamzero": 4,
            "dexmal": 3,
        }.get(family, max(3, round(0.25 * hz)))
        if family == "flux3-action" and "history_rows" in identity and eff_committed:
            default_lead = 7
        eff_lead = min(default_lead, eff_plan_rows - 1)

    return RolloutSchedule(
        control_hz=hz,
        committed_actions=eff_committed,
        chunk_fusion=eff_fusion,
        fusion_rows=eff_fusion_rows,
        hold_gripper_rows=hold_grip,
        plan_rows=eff_plan_rows,
        lead_steps=eff_lead,
    )


def build_yam_kinematics_and_conditioner(
    family: str,
    identity: Mapping[str, Any],
    *,
    control_hz: float,
    declared: Any = None,
    policy_adapter: str | None = None,
    checkpoint_uri: str = "",
    model_id: str = "",
    praxis_single_arm: bool = False,
    praxis_recipe_bimanual: bool = False,
    enable_joint_conditioner: bool = True,
) -> tuple[Any, Any, Any]:
    """Build ``(pose_actions, joint_conditioner, temporal_history)`` for live or sim rollout."""
    temporal_history = None
    if "history_rows" in identity:
        from temporal_joint_history import TemporalJointHistory

        temporal_history = TemporalJointHistory(identity["history_rows"])

    pose_actions = declared
    praxis_bimanual = family == "praxis1" and int(identity["state_dim"]) == 16
    if declared is None and family in TOOL_POSE_FAMILIES:
        from orchestral_session_bridge import PRAXIS_HOLESAW_BIMANUAL
        from tool_pose_actions import (
            HolesawBimanualActions,
            HolesawRecipeBimanualActions,
            HolesawRhoActions,
            HolesawSingleArmActions,
            HolesawVerneActions,
        )

        is_recipe_bi = praxis_recipe_bimanual or (
            family == "praxis1" and praxis_holesaw_recipe_bimanual(checkpoint_uri)
        )
        is_swapped_bi = (
            policy_adapter == PRAXIS_HOLESAW_BIMANUAL
            or (praxis_bimanual and not is_recipe_bi)
        )
        is_single = praxis_single_arm or (
            family == "praxis1" and praxis_holesaw_single_arm(checkpoint_uri)
        )
        adapter_cls = (
            HolesawRhoActions
            if family == "rho"
            else HolesawVerneActions
            if family == "verne"
            else HolesawRecipeBimanualActions
            if is_recipe_bi
            else HolesawBimanualActions
            if is_swapped_bi
            else HolesawSingleArmActions
        )
        tool_body = (
            "rho_tool"
            if family == "rho"
            else "grasp_site"
            if (praxis_bimanual or is_single or is_recipe_bi or family == "praxis1")
            else "gripper"
        )
        pose_actions = adapter_cls(
            model_path=YAM_URDF_PATH,
            base_body="base",
            tool_body=tool_body,
            joint_names=YAM_JOINTS,
            max_joint_step_rad=0.16 if family == "rho" else 0.12,
            control_hz=control_hz,
        )

    joint_conditioner = None
    if enable_joint_conditioner:
        from committed_range import ConveyorJointConditioner

        max_j1 = 0.02 if (family == "dexmal" and dexmal_legacy_pi_joint1(checkpoint_uri, model_id)) else None
        joint_conditioner = ConveyorJointConditioner(
            model_path=YAM_URDF_PATH,
            control_hz=control_hz,
            max_joint1=max_j1,
        )

    return pose_actions, joint_conditioner, temporal_history
