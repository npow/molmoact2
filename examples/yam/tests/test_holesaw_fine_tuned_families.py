"""Holesaw fine-tuned families: Rho's end-effector adapter, the 14-value single-arm layout, family defaults.

Run from the repository root (the rollout reads ``examples/yam/configs``), as the other rollout tests do.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from orchestral import IOSpec

import managed_rollout
from gripper_aperture import clip_predicted_aperture
from rollout_loop import checked_chunk
from orchestral_session_bridge import (
    SINGLE_ARM_IN_14,
    TOOL_POSE_QUAT_ADAPTER,
    OrchestralBridgeError,
    OrchestralSessionHost,
)
from tool_pose_actions import QuatToolPoseActions, UnreachableToolPose

# A control plane whose checkpoints declare no semantics, so the rollout falls back to the family tables.
UNDECLARED_HTTP = SimpleNamespace(
    post=lambda path, json=None, timeout=None: SimpleNamespace(raise_for_status=lambda: None,
                                                               json=lambda: {"ioSpec": {"stateDim": 7}}),
    close=lambda: None)

YAM = Path(__file__).resolve().parents[1]
URDF = YAM / "configs" / "yam_holesaw_kinematics.urdf"
JOINTS = [f"joint{i}" for i in range(1, 7)]
HOLESAW = "Pick up the hole saws from the moving conveyor belt and place them in the red case"

# Rho's own conversion (rho/src/convert_to_rho_v3.py + yam_fk.py), re-implemented here with numpy only.
_FK = [
    ((0, 0, 0.068), (0, 1.5708, 3.1416), (-1, 0, 0)),
    ((-0.0455, -0.0339, -0.02), (0, 0, -3.14159), (0, 1, 0)),
    ((0, -0.0688, 0.264), (0, 0, -3.14159), (0, 1, 0)),
    ((-0.0600003, -0.0688, -0.244999), (0, 0, 0), (0, 1, 0)),
    ((-0.0405003, 0.0338995, -0.0739989), (0, 0, 0), (1, 0, 0)),
    ((0.0404996, 0, -0.0356), (3.1415926535897927, 0, 1.5707963267949736), (0, 0, 1)),
]
T_TOOL = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])
D_LEFT = np.array([-0.00304, 0.00147, 0.00349])


def rho_eef(joints):
    """Position and rotation matrix of Rho's tool frame in the arm base frame."""
    def rpy(r, p, y):
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]])

    position, rotation = np.zeros(3), np.eye(3)
    for (xyz, angles, axis), q in zip(_FK, joints[:6]):
        a = np.asarray(axis, float)
        k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        position = position + rotation @ np.asarray(xyz)
        rotation = rotation @ rpy(*angles) @ (np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * (k @ k))
    return position + rotation @ D_LEFT, rotation @ T_TOOL


def quat_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1)))


def adapter(max_step=0.06, **kwargs):
    return QuatToolPoseActions(model_path=URDF, base_body="base", tool_body="rho_tool", joint_names=JOINTS,
                               max_joint_step_rad=max_step, **kwargs)


# Realistic Holesaw-range configurations: [j1..j6, gripper].
CONFIGS = np.array([
    [-0.03, 2.15, 1.62, -0.82, -0.35, -1.55, 0.00],
    [-0.90, 1.83, 1.47, -1.23, 0.09, 0.87, 0.04],
    [0.05, 0.90, 0.80, -0.60, 0.20, 0.30, 0.90],
    [-0.60, 1.40, 2.10, -1.10, -0.20, -0.70, 0.50],
    [0.10, 2.40, 2.00, -0.30, 0.30, 1.30, 1.00],
])


def test_state_is_rhos_tool_frame_and_the_gripper_is_not_inverted():
    ik = adapter()
    for joints in CONFIGS:
        state = ik.state(joints)
        assert state.shape == (8,) and state.dtype == np.float32
        position, rotation = rho_eef(joints)
        np.testing.assert_allclose(state[:3], position, atol=2e-6)
        assert angle_deg(quat_matrix(state[3:7].astype(float)), rotation) < 1e-3
        assert state[6] >= 0  # canonical hemisphere
        assert state[7] == pytest.approx(joints[6], abs=1e-6)


def test_tool_frame_matches_the_public_busybox_reference_without_a_base_offset():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "rho_yambox_reference.json").read_text())
    ik, position_mm, rotation_deg = adapter(), [], []
    for row in fixture["rows"]:
        state = ik.state(np.r_[row["joints"][:6], np.clip(row["joints"][6], 0, 1)])
        position_mm.append(1000 * np.linalg.norm(state[:3] - row["eef"][:3]))
        rotation_deg.append(angle_deg(quat_matrix(state[3:7].astype(float)), quat_matrix(np.array(row["eef"][3:7]))))
    # The tool transform was fitted to this data with no base offset; a wrong base frame would be a bias, not noise.
    assert np.median(position_mm) < 1.0 and max(position_mm) < 3.5
    assert max(rotation_deg) < 0.05


def test_round_trip_recovers_the_joints_from_a_warm_start():
    ik, rng = adapter(), np.random.default_rng(0)
    for joints in CONFIGS:
        row = ik.state(joints)
        start = joints.copy()
        start[:6] += rng.uniform(-0.05, 0.05, 6)
        solved, = ik.actions([row], start)
        np.testing.assert_allclose(solved[:6], joints[:6], atol=1e-3)
        assert solved[6] == pytest.approx(joints[6], abs=1e-6)


def test_a_chunk_is_solved_row_by_row_with_a_bounded_step_and_clipped_gripper():
    ik = adapter()
    start = CONFIGS[0]
    goal = CONFIGS[0] + np.array([0.3, -0.2, 0.1, 0.2, 0.25, -0.2, 0.0])
    path = np.linspace(start, goal, 32)
    rows = np.stack([ik.state(joint) for joint in path]).astype(np.float64)
    rows[:, 7] = np.linspace(0.3, 1.2, 32)  # an overshooting gripper is clipped, never inverted
    rows[3, 7] = -0.1
    solved = ik.actions(rows, start)
    assert solved.shape == (32, 7)
    np.testing.assert_allclose(solved[:, :6], path[:, :6], atol=1e-3)
    assert np.max(np.abs(np.diff(np.vstack([start[:6], solved[:, :6]]), axis=0))) <= 0.06 + 1e-6
    np.testing.assert_allclose(solved[:, 6], np.clip(rows[:, 7], 0, 1), atol=1e-6)


def test_the_first_row_may_lead_the_measured_joints_but_later_rows_stay_step_bounded():
    # In the 30 Hz Holesaw data the first action row is more than 0.06 rad from the measured joints in 59% of frames
    # (actions are leader commands), so row 0 must not be held to the per-row step bound.
    ik = adapter()
    measured = CONFIGS[0]
    lead = np.array([0.3, -0.2, 0.1, 0.2, 0.25, -0.2, 0.0])
    path = np.linspace(measured + lead, measured + lead + np.array([0.2, 0.1, -0.1, 0.05, 0.1, 0.1, 0.0]), 32)
    rows = np.stack([ik.state(joint) for joint in path]).astype(np.float64)
    solved = ik.actions(rows, measured)
    assert solved.shape == (32, 7)
    np.testing.assert_allclose(solved[:, :6], path[:, :6], atol=1e-3)
    assert np.max(np.abs(solved[0, :6] - measured[:6])) > 0.06
    assert np.max(np.abs(np.diff(solved[:, :6], axis=0))) <= 0.06 + 1e-6

    class StrictFirstRow(QuatToolPoseActions):
        first_row_max_step_rad = 0.06

    strict = StrictFirstRow(model_path=URDF, base_body="base", tool_body="rho_tool", joint_names=JOINTS,
                            max_joint_step_rad=0.06)
    with pytest.raises(UnreachableToolPose, match="row 0"):
        strict.actions(rows, measured)


def test_a_fixed_base_transform_moves_both_state_and_targets():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    shifted = adapter(base_rotation=rotation, base_translation=[0.3, -0.3, 0.3])
    plain = adapter()
    joints = CONFIGS[1]
    np.testing.assert_allclose(shifted.state(joints)[:3], rotation @ plain.state(joints)[:3] + [0.3, -0.3, 0.3], atol=1e-6)
    solved, = shifted.actions([shifted.state(joints)], joints)
    np.testing.assert_allclose(solved[:6], joints[:6], atol=1e-3)
    with pytest.raises(ValueError, match="rotation"):
        adapter(base_rotation=np.eye(3) * 2)


def test_unreachable_and_malformed_rows():
    ik = adapter()
    start = CONFIGS[0]
    good = ik.state(start).astype(np.float64)
    far = good.copy()
    far[:3] = 10
    command, = ik.actions([good], start)
    # A later unreachable row ends the chunk; an unreachable first row is an error.
    np.testing.assert_array_equal(ik.actions([good, far], start), [command])
    with pytest.raises(UnreachableToolPose, match="unreachable"):
        ik.actions([far], start)
    for bad in (np.r_[good[:3], 0, 0, 0, 0, good[7]], np.r_[good[:3], 5 * good[3:7], good[7]], np.full(8, np.nan)):
        with pytest.raises(ValueError):
            ik.actions([bad], start)
    with pytest.raises(ValueError, match="width 8"):
        ik.actions(np.zeros((2, 10)), start)


def test_checked_chunk_drives_the_adapter_through_the_rollout_path():
    ik, start = adapter(), CONFIGS[2]
    path = np.linspace(start, start + np.array([0.2, 0.1, -0.1, 0.1, 0.1, 0.1, 0.0]), 32)
    rows = np.stack([ik.state(joint) for joint in path])
    seen = {}

    def predict(*, cameras, state, instruction, episode_start, **kwargs):
        seen.update(state=state, kwargs=kwargs)
        return SimpleNamespace(actions=rows)

    chunk, _ = checked_chunk(SimpleNamespace(predict=predict), {}, start, HOLESAW, episode_start=True,
                             action_shape=(32, 8), pose_actions=ik, model_label="rho", max_plan_rows=32)
    np.testing.assert_allclose(seen["state"], ik.state(start), atol=1e-6)
    assert seen["kwargs"] == {}  # no committed actions or noise seed
    np.testing.assert_allclose(chunk[:, :6], path[:, :6], atol=1e-3)


@pytest.mark.parametrize("names", [("observation.image.0", "observation.image.1"),
                                   ("observation.image.0", "observation.image.1", "observation.image.2")])
def test_rho_cameras_and_geometry(names):
    host = OrchestralSessionHost(deployment_id="metadata-only", policy_adapter=TOOL_POSE_QUAT_ADAPTER)
    host._configure(IOSpec(cameras={name: (256, 256) for name in reversed(names)}, state_dim=8, action_shape=(32, 8)))
    assert host.identity["camera_mapping"] == dict(zip(("top", "left", "right"), names))
    assert (host.identity["state_dim"], host.identity["action_dim"], host.identity["action_horizon"]) == (8, 8, 32)
    for state_dim, action in ((7, 7), (8, 13), (16, 16)):
        with pytest.raises(OrchestralBridgeError, match="unsupported checkpoint state/action"):
            OrchestralSessionHost(deployment_id="m", policy_adapter=TOOL_POSE_QUAT_ADAPTER)._configure(
                IOSpec(cameras={n: (8, 8) for n in names}, state_dim=state_dim, action_shape=(32, action)))
    # The numbering is only meaningful for this adapter, and a lone wrist view is never guessed.
    with pytest.raises(OrchestralBridgeError):
        OrchestralSessionHost(deployment_id="m")._configure(
            IOSpec(cameras={n: (8, 8) for n in names}, state_dim=7, action_shape=(32, 7)))
    with pytest.raises(OrchestralBridgeError, match="overhead"):
        OrchestralSessionHost(deployment_id="m", policy_adapter=TOOL_POSE_QUAT_ADAPTER)._configure(
            IOSpec(cameras={"observation.image.1": (8, 8)}, state_dim=8, action_shape=(32, 8)))


def test_aw0_single_arm_layout_geometry_and_cameras():
    spec = IOSpec(cameras={"cam_left_wrist": (8, 8), "cam_high": (8, 8)}, state_dim=14, action_shape=(32, 14))
    host = OrchestralSessionHost(deployment_id="metadata-only", policy_adapter=SINGLE_ARM_IN_14)
    host._configure(spec)
    assert host.identity["camera_mapping"] == {"top": "cam_high", "left": "cam_left_wrist"}
    assert (host.identity["state_dim"], host.identity["action_dim"]) == (14, 14)
    with pytest.raises(OrchestralBridgeError):  # cam_high is not a role word for the generic mapping
        OrchestralSessionHost(deployment_id="m")._configure(spec)
    with pytest.raises(OrchestralBridgeError, match="unsupported checkpoint state/action"):
        OrchestralSessionHost(deployment_id="m", policy_adapter=SINGLE_ARM_IN_14)._configure(
            IOSpec(cameras={"cam_high": (8, 8)}, state_dim=7, action_shape=(32, 7)))


def test_the_parked_right_arm_never_reaches_the_robot():
    parked = managed_rollout.ISAAC_PARKED_RIGHT_ARM
    measured = np.array([0.1, 1.0, 1.0, -0.5, 0.0, 0.2, 0.4])
    left = np.linspace(measured, measured + 0.1, 32)
    worker_chunk = np.concatenate([left, np.full((32, 7), 9.0)], axis=1).astype(np.float32)  # right half is junk
    seen = {}

    def predict(*, cameras, state, instruction, episode_start, **kwargs):
        seen["state"] = state
        return SimpleNamespace(actions=worker_chunk)

    chunk, _ = checked_chunk(SimpleNamespace(predict=predict), {}, measured, HOLESAW, episode_start=True,
                             action_shape=(32, 14), model_label="aw0", state_padding=parked)
    assert chunk.shape == (32, 7)
    np.testing.assert_allclose(chunk, left, atol=1e-6)
    assert not np.any(chunk == 9.0)
    np.testing.assert_array_equal(seen["state"][7:], parked)
    np.testing.assert_allclose(seen["state"][:7], measured, atol=1e-6)


@pytest.mark.parametrize("model, family", [
    ("rho", "rho"), ("rho-holesaw-ft", "rho"), ("dreamzero", "dreamzero"), ("dreamzero-yam", "dreamzero"),
    ("fastwam", "fastwam"), ("fastwam-yam-2cam", "fastwam"), ("dw05", "dw05"), ("dw05-holesaw", "dw05"),
    ("aw0", "aw0"), ("aw0-holesaw", "aw0"),
    ("pi05-holesaw", "pi05"), ("holesaw-api-full", "pi05"), ("praxis1", "praxis1"),
    ("longwam-x", "longwam"), ("isaac05", "isaac05"),
    ("flux3-yam-holesaw-rtc", "flux3-action"), ("flux3-yam-holesa-414532", "flux3-action"),
    ("dexmal-dw05", "dexmal"), ("dm05-holesaw", "dexmal"),
    ("rhodium", None), ("dw055", None), ("aw01", None),
])
def test_policy_family_selection(model, family):
    assert managed_rollout.policy_family(model) == family


@pytest.mark.parametrize("family, identity, hz, lead, rows", [
    ("rho", dict(state_dim=8, action_dim=8, action_horizon=32), 30, 9, 24),
    ("aw0", dict(state_dim=14, action_dim=14, action_horizon=32), 30, 6, 20),
    ("dreamzero", dict(state_dim=7, action_dim=7, action_horizon=24), 15, 3, 12),
    ("fastwam", dict(state_dim=7, action_dim=7, action_horizon=32), 30, 6, 20),
    ("dw05", dict(state_dim=7, action_dim=7, action_horizon=32), 15, 3, 12),
    ("praxis1", dict(state_dim=16, action_dim=26, action_horizon=24), 15, 6, 24),
    ("gr00t", dict(state_dim=7, action_dim=7, action_horizon=16), 15, 2, 8),
    ("molmoact2", dict(state_dim=7, action_dim=7, action_horizon=16), 15, 2, 8),
    ("longwam", dict(state_dim=7, action_dim=7, action_horizon=32), 30, 6, 20),
    ("flux3-action", dict(state_dim=7, action_dim=7, action_horizon=32), 30, 6, 20),
    ("dexmal", dict(state_dim=7, action_dim=7, action_horizon=16), 15, 2, 8),
    ("isaac05", dict(state_dim=14, action_dim=14, action_horizon=60), 30, 6, 20),
])
def test_rollout_defaults_per_family(family, identity, hz, lead, rows, tmp_path, monkeypatch):
    class SettingsSaved(Exception):
        pass

    saved = {}

    def save_settings(path, settings):
        saved.update(settings)
        raise SettingsSaved

    monkeypatch.chdir(YAM.parents[1])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(managed_rollout, "record_settings", save_settings)
    args = SimpleNamespace(policy_family=family, control_hz=None, prefetch_lead_steps=None, plan_rows=None,
                           chunk_fusion="splice", fusion_rows=4, shadow=False,
                           instruction="go", rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None)
    identity = dict(identity, camera_mapping={"top": "a", "left": "b"})
    with pytest.raises(SettingsSaved):
        managed_rollout.rollout_joint_policy(None, identity, args)
    assert (saved["control_hz"], saved["prefetch_lead_steps"], saved["plan_rows"]) == (hz, lead, rows)
    assert saved["committed_actions"] is True


def test_a_rollout_rejects_a_contract_the_family_cannot_drive(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    args = SimpleNamespace(policy_family="aw0", control_hz=None, prefetch_lead_steps=None, plan_rows=None,
                           chunk_fusion="splice")
    with pytest.raises(SystemExit, match="Unexpected aw0 contract"):
        managed_rollout.rollout_joint_policy(
            None, dict(state_dim=7, action_dim=7, action_horizon=32, camera_mapping={}), args)


@pytest.mark.parametrize("model, instruction, adapter", [
    ("rho", HOLESAW, TOOL_POSE_QUAT_ADAPTER),
    ("dreamzero", HOLESAW, "identity"),
    ("fastwam", HOLESAW, "identity"),
    ("dw05", HOLESAW, "identity"),
    ("aw0", HOLESAW, SINGLE_ARM_IN_14),
    ("gr00t", HOLESAW, "gr00t_yam"),
    ("gr00t-baked-conveyor", HOLESAW, "gr00t_yam"),
    ("molmoact2-holesaw-15hz-2cam-conveyor", HOLESAW, "identity"),
])
def test_cli_selects_the_family_instruction_and_adapter(model, instruction, adapter, monkeypatch):
    class Opened(Exception):
        pass

    captured = {}

    def host(**kwargs):
        captured.update(kwargs)
        raise Opened

    monkeypatch.chdir(YAM.parents[1])
    monkeypatch.setattr(sys, "argv", ["managed_rollout.py"])
    monkeypatch.setattr(managed_rollout, "Orchestral", lambda: SimpleNamespace(
        deployments=SimpleNamespace(get=lambda _: SimpleNamespace(model_id=model, checkpoint_uri="")),
        _http=UNDECLARED_HTTP))
    monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", host)
    with pytest.raises(Opened):
        managed_rollout.main()
    assert (captured["instruction"], captured["policy_adapter"]) == (instruction, adapter)


@pytest.mark.parametrize("model", ["rho", "dreamzero", "fastwam", "dw05", "aw0"])
def test_fine_tuned_families_take_no_noise_seed(model, monkeypatch, capsys):
    monkeypatch.setattr(managed_rollout, "Orchestral", lambda: SimpleNamespace(
        deployments=SimpleNamespace(get=lambda _: SimpleNamespace(model_id=model)),
        _http=UNDECLARED_HTTP))
    monkeypatch.setattr(sys, "argv", ["managed_rollout.py", "--noise-seed", "0"])
    with pytest.raises(SystemExit):
        managed_rollout.main()
    assert "does not support --noise-seed" in capsys.readouterr().err


def test_overshooting_gripper_is_clipped_for_diffusion_families_only():
    overshoot = np.array([-0.2, 0.5, 1.3])
    for family in ("dreamzero", "fastwam", "dw05", "aw0", "longwam", "isaac05", "dexmal", "rho", "flux3-action"):
        np.testing.assert_array_equal(clip_predicted_aperture(overshoot, family), [0, 0.5, 1])
    with pytest.raises(ValueError, match="outside the accepted"):
        clip_predicted_aperture(overshoot, "gr00t")
    with pytest.raises(ValueError, match="non-finite"):
        clip_predicted_aperture(np.array([np.nan]), "dreamzero")


# --- Committed actions (RTC): always on, in the worker's own action space ------------------------------------

IDENTITIES = {  # a plausible contract per family of the table; pi05 runs through rtc_rollout.py instead
    "gr00t": dict(state_dim=7, action_dim=7, action_horizon=16),
    "molmoact2": dict(state_dim=7, action_dim=7, action_horizon=30),
    "dexmal": dict(state_dim=7, action_dim=7, action_horizon=16),
    "praxis1": dict(state_dim=8, action_dim=13, action_horizon=24),
    "verne": dict(state_dim=7, action_dim=10, action_horizon=16),
    "isaac05": dict(state_dim=7, action_dim=7, action_horizon=30),
    "flux3-action": dict(state_dim=7, action_dim=7, action_horizon=32),
    "longwam": dict(state_dim=7, action_dim=7, action_horizon=32),
    "rho": dict(state_dim=8, action_dim=8, action_horizon=32),
    "dreamzero": dict(state_dim=7, action_dim=7, action_horizon=24),
    "fastwam": dict(state_dim=7, action_dim=7, action_horizon=32),
    "dw05": dict(state_dim=7, action_dim=7, action_horizon=32),
    "aw0": dict(state_dim=14, action_dim=14, action_horizon=32),
}


def _families():
    return sorted({family for _, family in managed_rollout.FAMILY_PREFIXES})


def _rollout_settings(family, tmp_path, monkeypatch, **extra):
    saved = {}

    class Stop(Exception):
        pass

    def save(path, settings):
        saved.update(settings)
        raise Stop

    monkeypatch.chdir(YAM.parents[1])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(managed_rollout, "record_settings", save)
    args = SimpleNamespace(policy_family=family, control_hz=None, prefetch_lead_steps=None, plan_rows=None,
                           chunk_fusion="splice", fusion_rows=4, shadow=False, instruction="go",
                           rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None, **extra)
    with pytest.raises(Stop):
        managed_rollout.rollout_joint_policy(None, dict(IDENTITIES[family], camera_mapping={"top": "a", "left": "b"}), args)
    return saved


def test_committed_actions_rule_and_its_temporary_exceptions(tmp_path, monkeypatch):
    """Committed actions (RTC) are on by default for every single family."""
    assert set(IDENTITIES) | {"pi05"} == set(_families()), "a new family needs an entry in IDENTITIES and its tests"
    for family in IDENTITIES:
        saved = _rollout_settings(family, tmp_path, monkeypatch)
        assert saved["committed_actions"] is True and saved["prefetch_lead_steps"] >= 1, family
        # Only --no-committed-actions opts out; committed_actions=False alone keeps default-on RTC.
        assert _rollout_settings(family, tmp_path, monkeypatch, committed_actions=False)["committed_actions"] is True


def test_pi05_runs_through_real_time_chunking(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["managed_rollout.py"])
    monkeypatch.setattr(managed_rollout, "Orchestral", lambda: SimpleNamespace(
        deployments=SimpleNamespace(get=lambda _: SimpleNamespace(model_id="pi05")),
        _http=UNDECLARED_HTTP))
    started = []
    monkeypatch.setattr(managed_rollout.rtc_rollout, "main", lambda argv=None: started.append(list(argv or ())) or 0)
    managed_rollout.main()
    assert started and "--orchestral-deployment" in started[0]


def _cli(model, monkeypatch):
    monkeypatch.setattr(managed_rollout, "Orchestral", lambda: SimpleNamespace(
        deployments=SimpleNamespace(get=lambda _: SimpleNamespace(model_id=model, checkpoint_uri="")),
        _http=UNDECLARED_HTTP))


def test_there_is_no_opt_out_for_the_other_families(monkeypatch, capsys):
    _cli("verne", monkeypatch)
    for argv, message in ((["--no-committed-actions"], "unrecognized arguments"),
                          (["--chunk-fusion", "rail"], "committed actions are on"),
                          (["--prefetch-lead-steps", "0"], "committed actions are on")):
        monkeypatch.setattr(sys, "argv", ["managed_rollout.py", *argv])
        with pytest.raises(SystemExit) as error:
            managed_rollout.main()
        assert error.value.code == 2 and message in capsys.readouterr().err


class _Opened(Exception):
    pass


def _fake_host(supported, calls):
    cameras = {"a": (4, 4), "b": (4, 4)}

    def predict(**kwargs):
        calls.append(kwargs)
        horizon, width = IDENTITY["action_horizon"], IDENTITY["action_dim"]
        return SimpleNamespace(actions=np.full((horizon, width), 0.5, np.float32))

    return SimpleNamespace(
        identity=dict(IDENTITY, camera_mapping={"top": "a"}, model_ref="mdl_example"),
        supports_committed_actions=lambda: supported, begin_episode=lambda: None,
        session=SimpleNamespace(predict=predict, grant=SimpleNamespace(io_spec=SimpleNamespace(cameras=cameras))))


IDENTITY = dict(state_dim=7, action_dim=7, action_horizon=8)


@pytest.mark.parametrize("family", ["dreamzero", "fastwam", "dw05"])
def test_default_off_families_start_against_a_worker_without_committed_actions(family):
    calls = []
    managed_rollout.probe(_fake_host(False, calls), family, "go", committed_actions=False)
    assert len(calls) == 1 and "committed_actions" not in calls[0]


@pytest.mark.parametrize("family", ["dreamzero", "fastwam", "dw05"])
def test_opting_in_on_a_worker_without_support_is_a_hard_error(family):
    calls = []
    with pytest.raises(SystemExit, match="plugin must implement"):
        managed_rollout.probe(_fake_host(False, calls), family, "go", committed_actions=True)
    assert not calls
    managed_rollout.probe(_fake_host(True, calls), family, "go", committed_actions=True)
    assert "committed_actions" in calls[-1]


@pytest.mark.parametrize("model", ["rho", "dreamzero"])
def test_the_cli_runs_rho_and_dreamzero_with_committed_actions_by_default_and_supports_opt_out(model, monkeypatch):
    seen = {}

    def run(argv, *, worker_supports=True):
        seen.clear()
        monkeypatch.chdir(YAM.parents[1])
        monkeypatch.setattr(sys, "argv", ["managed_rollout.py", *argv])
        _cli(model, monkeypatch)
        monkeypatch.setattr(managed_rollout, "probe", lambda h, f, i, **kw: seen.update(kw))
        monkeypatch.setattr(managed_rollout, "rollout_joint_policy", lambda *a: None)

        class Host(SimpleNamespace):
            def open(self):
                return {}

            def supports_committed_actions(self):
                return worker_supports

            def close(self):
                pass

        monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", lambda **kw: Host(**kw))
        managed_rollout.main()
        return seen["committed_actions"]

    assert run([]) is True
    assert run(["--no-committed-actions"]) is False
    assert run(["--no-committed-actions", "--chunk-fusion", "rail"]) is False
    # Stale un-redeployed worker advertising no RTC support falls back cleanly to crossfade unless forced.
    assert run([], worker_supports=False) is False
    monkeypatch.setattr(sys, "argv", ["managed_rollout.py", "--committed-actions", "--chunk-fusion", "rail"])
    with pytest.raises(SystemExit):
        managed_rollout.main()


@pytest.mark.parametrize("family", sorted(IDENTITIES) + ["pi05"])
def test_a_worker_without_committed_actions_is_refused_with_its_contract(family):
    identity = IDENTITIES.get(family, dict(state_dim=7, action_dim=7, action_horizon=15))
    host = SimpleNamespace(identity=dict(identity, model_ref="mdl_example"), supports_committed_actions=lambda: False,
                           session=None)
    with pytest.raises(SystemExit) as error:
        managed_rollout.probe(host, family, "go", committed_actions=True)
    message = str(error.value)
    assert family in message and "mdl_example" in message and "plugin must implement" in message
    assert f"(k, {identity['action_dim']})" in message and "first k rows equal it exactly" in message


def _echo(seen, tail):
    def predict(*, cameras, state, instruction, episode_start, committed_actions=None, **kwargs):
        seen["state"], seen["committed"] = state, committed_actions
        prefix = np.zeros((0,) + tail.shape[1:], np.float32) if committed_actions is None else committed_actions
        return SimpleNamespace(actions=np.concatenate([prefix, tail[len(prefix):]]).astype(np.float32))
    return predict


def test_rho_commits_the_queued_joint_targets_as_tool_poses():
    ik = adapter()
    start = CONFIGS[2]
    path = np.linspace(start, start + np.array([0.3, 0.2, -0.2, 0.2, 0.2, 0.2, 0.0]), 36)
    queued = path[:6].astype(np.float32)
    tail = np.stack([ik.state(joint) for joint in path[2:34]])
    seen = {}
    chunk, _ = checked_chunk(SimpleNamespace(predict=_echo(seen, tail)), {}, start, HOLESAW, episode_start=False,
                             action_shape=(32, 8), pose_actions=ik, model_label="rho", max_plan_rows=32,
                             committed_actions=queued)
    assert seen["committed"].shape == (6, 8)
    np.testing.assert_array_equal(seen["committed"], np.stack([ik.state(q) for q in queued]))
    np.testing.assert_array_equal(chunk[:6, :6], queued[:, :6])  # the executed targets stay exactly as queued
    assert chunk.shape == (32, 7)
    # Rows after the prefix start at the last queued target, within the step bound.
    assert np.max(np.abs(chunk[6, :6] - queued[-1, :6])) <= 0.06 + 1e-6


def test_aw0_commits_padded_rows_and_the_right_arm_never_leaks():
    parked = managed_rollout.ISAAC_PARKED_RIGHT_ARM
    measured = np.array([0.1, 1.0, 1.0, -0.5, 0.0, 0.2, 0.4], np.float32)
    queued = np.linspace(measured, measured + 0.05, 4).astype(np.float32)
    tail = np.concatenate([np.linspace(measured, measured + 0.3, 32), np.full((32, 7), 9.0)], axis=1)
    seen = {}
    chunk, _ = checked_chunk(SimpleNamespace(predict=_echo(seen, tail)), {}, measured, HOLESAW, episode_start=False,
                             action_shape=(32, 14), model_label="aw0", state_padding=parked, committed_actions=queued)
    assert seen["committed"].shape == (4, 14)
    np.testing.assert_array_equal(seen["committed"][:, :7], queued)
    np.testing.assert_array_equal(seen["committed"][:, 7:], np.broadcast_to(parked, (4, 7)))
    assert chunk.shape == (32, 7) and not np.any(chunk == 9.0)
    np.testing.assert_array_equal(chunk[:4], queued)


@pytest.mark.parametrize("family", ["dreamzero", "fastwam", "dw05"])
def test_joint_families_commit_the_absolute_queued_joint_rows(family):
    measured = np.array([0.1, 1.0, 1.0, -0.5, 0.0, 0.2, 0.4], np.float32)
    queued = np.linspace(measured, measured + 0.05, 3).astype(np.float32)
    tail = np.linspace(measured, measured + 0.3, 24).astype(np.float32)
    seen = {}
    chunk, _ = checked_chunk(SimpleNamespace(predict=_echo(seen, tail)), {}, measured, HOLESAW, episode_start=False,
                             action_shape=(24, 7), model_label=family, committed_actions=queued)
    np.testing.assert_array_equal(seen["committed"], queued)
    np.testing.assert_array_equal(chunk[:3], queued)


def test_verne_commits_tool_poses_in_the_rows_its_worker_returns():
    from tool_pose_actions import ToolPoseActions

    ik = ToolPoseActions(model_path=URDF, base_body="base", tool_body="gripper", joint_names=JOINTS,
                         max_joint_step_rad=0.12)
    queued = np.linspace(CONFIGS[2], CONFIGS[2] + 0.05, 3).astype(np.float32)
    rows = ik.committed(queued, matrix_policy=False)
    assert rows.shape == (3, 10)
    solved = ik.actions(rows, queued[0])
    np.testing.assert_allclose(solved[:, :6], queued[:, :6], atol=2e-3)
    np.testing.assert_allclose(solved[:, 6], queued[:, 6], atol=1e-6)
    assert ik.committed(queued).shape == (3, 13)  # the Praxis layout is unchanged


def test_single_arm_praxis_defaults_to_rtc_21_rows_and_supports_crossfade_opt_out(tmp_path, monkeypatch):
    def run(**extra):
        saved = {}

        class Stop(Exception):
            pass

        def save(path, settings):
            saved.update(settings)
            raise Stop

        monkeypatch.chdir(YAM.parents[1])
        monkeypatch.setattr("builtins.input", lambda _: "")
        monkeypatch.setattr(managed_rollout, "record_settings", save)
        args = SimpleNamespace(
            policy_family="praxis1", control_hz=None, prefetch_lead_steps=None, plan_rows=None,
            chunk_fusion=None, fusion_rows=None, shadow=False, instruction="go",
            rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None,
            praxis_holesaw_single_arm=True, **extra,
        )
        with pytest.raises(Stop):
            managed_rollout.rollout_joint_policy(
                None, dict(IDENTITIES["praxis1"], camera_mapping={"top": "a", "left": "b"}), args
            )
        return saved

    saved = run()
    assert saved["committed_actions"] is True
    assert saved["chunk_fusion"] == "splice"
    assert saved["fusion_rows"] == 4
    assert saved["plan_rows"] == 21
    assert saved["prefetch_lead_steps"] == 6
    opted_out = run(no_committed_actions=True)
    assert opted_out["committed_actions"] is False
    assert opted_out["chunk_fusion"] == "crossfade"
    assert opted_out["fusion_rows"] == 3


@pytest.mark.parametrize("family, expected_lead, expected_rows", [
    ("gr00t", 2, 8),
    ("molmoact2", 2, 8),
])
def test_gr00t_and_molmoact2_support_no_committed_actions_crossfade(
    family, expected_lead, expected_rows, tmp_path, monkeypatch
):
    saved = {}

    class Stop(Exception):
        pass

    def save(path, settings):
        saved.update(settings)
        raise Stop

    monkeypatch.chdir(YAM.parents[1])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(managed_rollout, "record_settings", save)
    args = SimpleNamespace(
        policy_family=family, control_hz=None, prefetch_lead_steps=None, plan_rows=None,
        chunk_fusion=None, fusion_rows=None, shadow=False, instruction="go",
        rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None,
        no_committed_actions=True,
    )
    with pytest.raises(Stop):
        managed_rollout.rollout_joint_policy(
            None, dict(state_dim=7, action_dim=7, action_horizon=16, camera_mapping={"top": "a", "left": "b"}), args
        )
    assert saved["committed_actions"] is False
    assert saved["chunk_fusion"] == "crossfade"
    assert saved["fusion_rows"] == 3
    assert saved["prefetch_lead_steps"] == expected_lead
    assert saved["plan_rows"] == expected_rows


def test_holesaw_rho_actions_keeps_off_manifold_and_sub_stop_chunks_whole():
    from policy_resolver import build_yam_policy_components

    ik, *_ = build_yam_policy_components(
        "rho",
        {"state_dim": 8, "action_dim": 8, "action_horizon": 20},
        control_hz=30.0,
        enable_joint_conditioner=False,
    )
    start = CONFIGS[2]
    path = np.linspace(start, start + np.array([0.2, 0.3, -0.1, 0.2, 0.1, 0.3, 0.0]), 20)
    rows = np.stack([ik.state(joint) for joint in path]).astype(np.float64)
    angle = np.deg2rad(3.0)
    dq = np.array([np.sin(angle / 2), 0.0, 0.0, np.cos(angle / 2)])
    for i in range(len(rows)):
        x, y, z, w = rows[i, 3:7]
        qx = w * dq[0] + x * dq[3] + y * dq[2] - z * dq[1]
        qy = w * dq[1] - x * dq[2] + y * dq[3] + z * dq[0]
        qz = w * dq[2] + x * dq[1] - y * dq[0] + z * dq[3]
        qw = w * dq[3] - x * dq[0] - y * dq[1] - z * dq[2]
        rows[i, 3:7] = [qx, qy, qz, qw]
    solved = ik.actions(rows, start)
    assert solved.shape == (20, 7)
    for q_sol, target in zip(solved, rows):
        assert np.linalg.norm(ik.state(q_sol)[:3] - target[:3]) < 0.005


def test_dexmal_holesaw_defaults_to_rtc_and_shifts_legacy_pi_joint1_via_joint_actions(tmp_path, monkeypatch):
    from policy_resolver import build_yam_policy_components

    seen = {}

    def predict(*, cameras, state, instruction, episode_start, **kwargs):
        seen["state"] = state.copy()
        seen["kwargs"] = kwargs
        out = np.tile(np.array([np.pi + 0.25, 1.5, 1.0, -0.2, -0.5, -0.8, 0.9], dtype=np.float32), (10, 1))
        return SimpleNamespace(actions=out)

    measured = np.array([-0.04, 0.01, 0.01, -0.07, 0.0, -0.05, 0.0], dtype=np.float32)
    assert managed_rollout.dexmal_legacy_pi_joint1(
        "file:///cache/private-checkpoints/dm05-holesaw-step002000-60a890d7",
        "dm05-holesaw-single-arm-inductor-private",
    )
    assert not managed_rollout.dexmal_legacy_pi_joint1("hf://orchestrallabs/dexmal-yam-holesaw-15hz", "dm05-15hz")

    _, joint_actions, *_ = build_yam_policy_components(
        "dexmal",
        {"state_dim": 7, "action_dim": 7, "action_horizon": 10},
        control_hz=15.0,
        checkpoint_uri="file:///cache/private-checkpoints/dm05-holesaw-step002000-60a890d7",
        model_id="dm05-holesaw-single-arm-inductor-private",
        enable_joint_conditioner=False,
    )
    chunk, _ = checked_chunk(
        SimpleNamespace(predict=predict), {}, measured, HOLESAW, episode_start=True,
        action_shape=(10, 7), model_label="dexmal", max_plan_rows=10, joint_actions=joint_actions,
    )
    assert seen["state"][0] == pytest.approx(-0.04 + np.pi, abs=1e-5)
    assert measured[0] == pytest.approx(-0.04, abs=1e-6)  # caller buffer not mutated
    assert chunk.shape == (10, 7)
    assert chunk[0, 0] == pytest.approx(0.25, abs=1e-5)

    saved = {}

    class Stop(Exception):
        pass

    monkeypatch.chdir(YAM.parents[1])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(managed_rollout, "record_settings", lambda p, s: (saved.update(s), (_ for _ in ()).throw(Stop()))[0])
    args = SimpleNamespace(
        policy_family="dexmal", control_hz=None, prefetch_lead_steps=None, plan_rows=None,
        chunk_fusion=None, fusion_rows=None, shadow=False, instruction=HOLESAW,
        rrd=tmp_path / "run.rrd", deployment="gentle-pig-lywk", seconds=30, noise_seed=None,
        holesaw_task=True,
    )
    with pytest.raises(Stop):
        managed_rollout.rollout_joint_policy(
            None, dict(state_dim=7, action_dim=7, action_horizon=10, camera_mapping={"top": "a", "left": "b"}), args
        )
    assert saved["committed_actions"] is True
    assert (saved["chunk_fusion"], saved["fusion_rows"], saved["prefetch_lead_steps"], saved["plan_rows"]) == (
        "splice", 4, 2, 8
    )


def test_temporal_flux3_joint_defaults_to_lead_7_and_warmup_timeout_scales_up(tmp_path, monkeypatch):
    transport = SimpleNamespace(_timeout_s=2.5, _closed=False)
    observed_timeouts = []

    def predict(*, cameras, state, instruction, episode_start, **kwargs):
        observed_timeouts.append(transport._timeout_s)
        return SimpleNamespace(actions=np.zeros((16, 7), dtype=np.float32))

    session = SimpleNamespace(predict=predict, _transport=transport, _dead=None)
    measured = np.zeros(7, dtype=np.float32)
    checked_chunk(session, {}, measured, HOLESAW, episode_start=True, action_shape=(16, 7), predict_timeout=15.0)
    checked_chunk(session, {}, measured, HOLESAW, episode_start=False, action_shape=(16, 7), predict_timeout=2.5)
    assert observed_timeouts == [15.0, 2.5]

    saved = {}

    class Stop(Exception):
        pass

    monkeypatch.chdir(YAM.parents[1])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(managed_rollout, "record_settings", lambda p, s: (saved.update(s), (_ for _ in ()).throw(Stop()))[0])
    args = SimpleNamespace(
        policy_family="flux3-action", control_hz=None, prefetch_lead_steps=None, plan_rows=None,
        chunk_fusion=None, fusion_rows=None, shadow=False, instruction=HOLESAW,
        rrd=tmp_path / "run.rrd", deployment="flux3-yam-holesa-946e57", seconds=30, noise_seed=None,
    )
    with pytest.raises(Stop):
        managed_rollout.rollout_joint_policy(
            None,
            dict(state_dim=7, action_dim=7, action_horizon=42, history_rows=8, camera_mapping={"top": "a", "left": "b"}),
            args,
        )
    assert saved["committed_actions"] is True
    assert (saved["chunk_fusion"], saved["prefetch_lead_steps"], saved["plan_rows"]) == ("splice", 7, 20)


def test_conveyor_tool_pose_class_unifies_nyquist_and_fingertip_dwell_across_praxis_rho_verne():
    from policy_resolver import build_yam_policy_components

    praxis_pose, *_ = build_yam_policy_components(
        "praxis1", {"state_dim": 8, "action_dim": 13, "action_horizon": 24},
        control_hz=15.0, praxis_single_arm=True, enable_joint_conditioner=False,
    )
    rho_pose, *_ = build_yam_policy_components(
        "rho", {"state_dim": 8, "action_dim": 8, "action_horizon": 32},
        control_hz=30.0, enable_joint_conditioner=False,
    )
    verne_pose, *_ = build_yam_policy_components(
        "verne", {"state_dim": 7, "action_dim": 10, "action_horizon": 16},
        control_hz=15.0, enable_joint_conditioner=False,
    )
    praxis = praxis_pose.kinematics
    rho = rho_pose.kinematics
    verne = verne_pose.kinematics
    # 200 ms physical dwell scales automatically with control_hz (3 rows at 15 Hz, 6 rows at 30 Hz).
    assert (praxis._effective_dwell_rows(), rho._effective_dwell_rows(), verne._effective_dwell_rows()) == (3, 6, 3)
    assert np.linalg.norm(praxis._fingertip_offset_in_tool) < 1e-6
    assert abs(np.linalg.norm(rho._fingertip_offset_in_tool) - 0.1347) < 0.01
    assert np.allclose(verne._fingertip_offset_in_tool, [0.0, 0.0, 0.1347], atol=1e-4)

    # Construct a belt-dive + premature lift trajectory where grasp_site dips to z = -0.020 m at c0=3,
    # closes the gripper, and tries to lift immediately by +25 mm while jaws are still closing.
    eye = np.eye(3, dtype=np.float64)
    # Point tool approach axis straight down toward belt: grasp_site Z down -> Rx(pi).
    r_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    z_tip_raw = np.array([0.04, 0.01, -0.015, -0.020, -0.005, 0.010, 0.025, 0.040, 0.055, 0.070], dtype=np.float64)
    g_open = np.array([1.0, 0.8, 0.5, 0.1, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # 1) Praxis (width 13, grasp_site, 1 = closed)
    praxis_rows = np.column_stack([
        np.full(10, 0.48), np.zeros(10), z_tip_raw,
        np.broadcast_to(r_down.ravel(), (10, 9)),
        1.0 - g_open,
    ])
    praxis_out = praxis.smooth_pose_chunk(praxis_rows)
    assert np.max(praxis_out[3:7, 2]) <= np.min(praxis_out[1:7, 2]) + 1e-6

    # 2) Verne (width 10 rot6d, gripper flange 13.47 cm above grasp_site when pointing down, 1 = open)
    flange_z = z_tip_raw + 0.1347
    verne_rows = np.column_stack([
        np.full(10, 0.48), np.zeros(10), flange_z,
        np.broadcast_to(r_down[:2].ravel(), (10, 6)),
        g_open,
    ])
    verne_out = verne.smooth_pose_chunk(verne_rows)
    assert np.max(verne_out[3:7, 2]) <= np.min(verne_out[1:7, 2]) + 1e-6

    # 3) Rho (width 8 xyzw quat, rho_tool near flange with +Z_rho pointing UP when gripper points down!)
    r_rho = np.eye(3, dtype=np.float64)  # rho_tool has rpy=(pi, 0, pi/2) from gripper, so R_rho=I means gripper down
    p_tip_offset_world = r_rho @ rho._fingertip_offset_in_tool
    rho_pos = np.column_stack([np.full(10, 0.48), np.zeros(10), z_tip_raw]) - p_tip_offset_world[None, :]
    rho_rows = np.column_stack([
        rho_pos,
        np.broadcast_to([0.0, 0.0, 0.0, 1.0], (10, 4)),
        g_open,
    ])
    rho_out = rho.smooth_pose_chunk(rho_rows)
    assert np.max(rho_out[3:10, 2]) <= np.min(rho_out[1:10, 2]) + 1e-6
    assert eye is not None


def test_rho_letterboxes_4x3_cameras_and_avoids_phase_inverted_zigzag(tmp_path, monkeypatch):
    from chunk_fusion import ChunkPlan
    from rollout_loop import frames_for_policy

    # 1) 640x480 -> 256x256 letterbox preserves 4:3 geometry in the center 192 rows with 32-px black bars.
    raw = np.full((480, 640, 3), 200, dtype=np.uint8)
    obs = {"front_camera_rgb": raw, "left_camera_rgb": raw}
    shapes = {"observation.image.0": (256, 256), "observation.image.1": (256, 256)}
    bindings = {"observation.image.0": "front_camera_rgb", "observation.image.1": "left_camera_rgb"}
    padded = frames_for_policy(obs, shapes, bindings, image_fit="pad")["observation.image.0"]
    stretched = frames_for_policy(obs, shapes, bindings, image_fit="stretch")["observation.image.0"]
    assert padded.shape == (256, 256, 3) and stretched.shape == (256, 256, 3)
    assert np.all(padded[:32] == 0) and np.all(padded[224:] == 0)
    assert np.all(padded[32:224] == 200)
    assert np.all(stretched == 200)

    # 2) CLI defaults for hs-rho resolve to 24 plan rows, lead 9, 6-row crossfade, and 6-row gripper hold.
    saved = {}

    class Stop(Exception):
        pass

    monkeypatch.chdir(YAM.parents[1])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(sys, "argv", ["managed_rollout.py", "--deployment", "hs-rho"])
    monkeypatch.setattr(
        managed_rollout,
        "Orchestral",
        lambda: SimpleNamespace(
            deployments=SimpleNamespace(
                get=lambda _: SimpleNamespace(
                    model_id="rho-yam-holesaw-678834",
                    checkpoint_uri="hf://orchestrallabs/rho-yam-holesaw-conveyor-2cam",
                )
            ),
            _http=SimpleNamespace(
                post=lambda *a, **k: SimpleNamespace(status_code=404, headers={}, text="not found"),
                close=lambda: None,
            ),
        ),
    )

    class FakeHost:
        def __init__(self, **kwargs):
            self.identity = dict(state_dim=8, action_dim=8, action_horizon=32, camera_mapping={"top": "a", "left": "b"})

        def open(self):
            return self.identity

        def close(self):
            pass

    monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", FakeHost)
    monkeypatch.setattr(managed_rollout, "probe", lambda *a, **k: None)
    monkeypatch.setattr(
        managed_rollout, "record_settings", lambda p, s: (saved.update(s), (_ for _ in ()).throw(Stop()))[0]
    )
    with pytest.raises(Stop):
        managed_rollout.main()
    from policy_resolver import resolve_default_semantics

    assert saved["committed_actions"] is True
    assert saved["chunk_fusion"] == "splice"
    assert saved["fusion_rows"] == 4
    assert saved["prefetch_lead_steps"] == 9
    assert saved["plan_rows"] == 24
    assert resolve_default_semantics("rho", {"state_dim": 8, "action_dim": 8})[0]["camera_fit"] == "pad"

    # 3) Under 5-tick 30 Hz inference latency + follower PD lag, (P=24, L=9, F=6, hold_g=6) eliminates
    # queue exhaustion and settles onto the chosen mode instead of oscillating +/-0.10 rad every chunk.
    def simulate_bimodal(plan_rows, lead_steps, fusion_rows, hold_g):
        plan = ChunkPlan("crossfade", blend_rows=fusion_rows, hold_gripper_rows=hold_g)
        q_meas = np.zeros(7, dtype=np.float32)
        q_meas[6] = 1.0
        in_flight = None
        cmds = []
        holds = 0
        req_count = 0
        for tick in range(90):
            if in_flight is not None and tick >= in_flight[0]:
                _, chunk, req_slot = in_flight
                in_flight = None
                plan.add(chunk, req_slot)
            if in_flight is None and len(plan) <= lead_steps:
                # Policy commits to whichever branch (+0.10 or -0.10) measured state is closer to;
                # chunk 1 picks +0.10 and chunk 2 jitters to -0.10 to test phase-lag limit cycles.
                target_y = -0.10 if req_count == 1 else (0.10 if (req_count == 0 or q_meas[0] >= 0.0) else -0.10)
                c = np.zeros((plan_rows, 7), dtype=np.float32)
                c[:, 0] = np.linspace(float(q_meas[0]), target_y, plan_rows)
                c[:, 6] = 0.95 if req_count == 1 else np.where(np.arange(plan_rows) >= 6, 0.02, 0.95)
                in_flight = (tick + 5, c, plan.slot)
                req_count += 1
            if plan:
                _, row = plan.pop()
                cmds.append(row.copy())
                # First-order follower PD lag (~4 ticks time constant at 30 Hz).
                q_meas[:6] += 0.25 * (row[:6] - q_meas[:6])
                q_meas[6] = row[6]
            else:
                holds += 1
        arr = np.asarray(cmds)
        tail = arr[-35:, 0]
        zero_crossings = int(np.sum(tail[:-1] * tail[1:] < 0))
        return holds, zero_crossings, float(np.ptp(tail)), arr

    old_holds, old_crossings, old_ptp, _ = simulate_bimodal(14, 5, 4, 0)
    new_holds, new_crossings, new_ptp, new_arr = simulate_bimodal(24, 9, 6, 6)
    assert old_crossings >= 4 and old_ptp > 0.15  # old (P=14, L=5) locks into a +/-0.10 limit cycle
    assert new_holds == 5  # only the 5 cold-start ticks before chunk 1 arrives; 0 steady-state holds
    assert new_crossings == 0 and new_ptp < 0.025  # settles cleanly onto one branch without zigzagging
    # Once chunk 1 closes the gripper at row 10, hold_gripper_rows=6 blocks jittered mid-pinch reopening.
    closed_at = int(np.argmax(new_arr[:, 6] < 0.1))
    assert np.all(new_arr[closed_at:closed_at + 6, 6] < 0.1)


def test_molmoact2_holesaw_deployment_defaults_to_crossfade_8_rows_and_opts_in_to_committed(tmp_path, monkeypatch):
    def run_cli(argv):
        saved = {}

        class Stop(Exception):
            pass

        monkeypatch.chdir(YAM.parents[1])
        monkeypatch.setattr("builtins.input", lambda _: "")
        monkeypatch.setattr(sys, "argv", ["managed_rollout.py", "--deployment", "hs-molmo", *argv])
        monkeypatch.setattr(
            managed_rollout,
            "Orchestral",
            lambda: SimpleNamespace(
                deployments=SimpleNamespace(
                    get=lambda _: SimpleNamespace(
                        model_id="molmoact2-yam-holesa-6dda1e",
                        checkpoint_uri="hf://orchestrallabs/molmoact2-yam-holesaw-15hz-two-camera@6dda1eb2",
                    )
                ),
                _http=SimpleNamespace(
                    post=lambda *a, **k: SimpleNamespace(status_code=404, headers={}, text="not found"),
                    close=lambda: None,
                ),
            ),
        )

        class FakeHost:
            def __init__(self, **kwargs):
                self.identity = dict(
                    state_dim=7, action_dim=7, action_horizon=16, camera_mapping={"top": "a", "left": "b"}
                )

            def open(self):
                return self.identity

            def close(self):
                pass

        monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", FakeHost)
        monkeypatch.setattr(managed_rollout, "probe", lambda *a, **k: None)
        monkeypatch.setattr(
            managed_rollout,
            "record_settings",
            lambda p, s: (saved.update(s), (_ for _ in ()).throw(Stop()))[0],
        )
        with pytest.raises(Stop):
            managed_rollout.main()
        return saved

    default_settings = run_cli([])
    assert default_settings["committed_actions"] is True
    assert default_settings["chunk_fusion"] == "splice"
    assert default_settings["fusion_rows"] == 4
    assert default_settings["prefetch_lead_steps"] == 2
    assert default_settings["plan_rows"] == 8

    opt_out_settings = run_cli(["--no-committed-actions"])
    assert opt_out_settings["committed_actions"] is False
    assert opt_out_settings["chunk_fusion"] == "crossfade"
    assert opt_out_settings["fusion_rows"] == 3
    assert opt_out_settings["prefetch_lead_steps"] == 2
    assert opt_out_settings["plan_rows"] == 8


@pytest.mark.parametrize("model_id, checkpoint_uri, state_dim, action_dim, horizon, hz, lead, rows, fusion_rows, hold_rows", [
    ("aw0-yam-holesaw-56c5a9", "hf://orchestrallabs/aw0-yam-holesaw-conveyor-2cam", 14, 14, 32, 30, 6, 20, 6, 6),
    ("fastwam-yam-hole-3a8a69", "hf://orchestrallabs/fastwam-yam-holesaw-conveyor-2cam", 7, 7, 32, 30, 6, 20, 6, 6),
    ("longwam-yam-hole-3b79de", "hf://orchestrallabs/longwam-yam-holesaw-two-camera", 7, 7, 32, 30, 6, 20, 6, 6),
    ("dexmal-dw05-yam-947e31", "hf://orchestrallabs/dexmal-dw05-yam-holesaw-two-camera", 7, 7, 16, 15, 2, 8, 3, 3),
])
def test_holesaw_deployments_default_to_rtc_and_support_crossfade_opt_out(
    model_id, checkpoint_uri, state_dim, action_dim, horizon, hz, lead, rows, fusion_rows, hold_rows,
    tmp_path, monkeypatch,
):
    from policy_resolver import resolve_rollout_schedule

    def run_cli(argv):
        saved = {}

        class Stop(Exception):
            pass

        monkeypatch.chdir(YAM.parents[1])
        monkeypatch.setattr("builtins.input", lambda _: "")
        monkeypatch.setattr(sys, "argv", ["managed_rollout.py", "--deployment", "sim-test", *argv])
        monkeypatch.setattr(
            managed_rollout,
            "Orchestral",
            lambda: SimpleNamespace(
                deployments=SimpleNamespace(
                    get=lambda _: SimpleNamespace(model_id=model_id, checkpoint_uri=checkpoint_uri)
                ),
                _http=SimpleNamespace(
                    post=lambda *a, **k: SimpleNamespace(status_code=404, headers={}, text="not found"),
                    close=lambda: None,
                ),
            ),
        )

        class FakeHost:
            def __init__(self, **kwargs):
                cams = {"top": "cam_high", "left": "cam_left_wrist"} if "aw0" in model_id else {"top": "a", "left": "b"}
                self.identity = dict(
                    state_dim=state_dim, action_dim=action_dim, action_horizon=horizon, camera_mapping=cams
                )

            def open(self):
                return self.identity

            def close(self):
                pass

        monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", FakeHost)
        monkeypatch.setattr(managed_rollout, "probe", lambda *a, **k: None)
        monkeypatch.setattr(
            managed_rollout,
            "record_settings",
            lambda p, s: (saved.update(s), (_ for _ in ()).throw(Stop()))[0],
        )
        with pytest.raises(Stop):
            managed_rollout.main()
        return saved

    default_settings = run_cli([])
    assert default_settings["committed_actions"] is True
    assert default_settings["chunk_fusion"] == "splice"
    assert default_settings["fusion_rows"] == 4
    assert default_settings["control_hz"] == hz
    assert default_settings["prefetch_lead_steps"] == lead
    assert default_settings["plan_rows"] == rows

    opt_out_settings = run_cli(["--no-committed-actions"])
    assert opt_out_settings["committed_actions"] is False
    assert opt_out_settings["chunk_fusion"] == "crossfade"
    assert opt_out_settings["fusion_rows"] == fusion_rows
    assert opt_out_settings["prefetch_lead_steps"] == lead
    assert opt_out_settings["plan_rows"] == rows
    sched = resolve_rollout_schedule(
        opt_out_settings["family"],
        {"state_dim": state_dim, "action_dim": action_dim, "action_horizon": horizon},
        no_committed_actions=True,
    )
    assert sched.hold_gripper_rows == hold_rows


def test_conveyor_joint_conditioner_blocks_midair_belt_closes_and_holds_trough_dwell():
    from committed_range import ConveyorJointConditioner
    from policy_resolver import build_yam_policy_components

    ik, *_ = build_yam_policy_components(
        "praxis1", {"state_dim": 8, "action_dim": 13, "action_horizon": 24},
        control_hz=15.0, praxis_single_arm=True, enable_joint_conditioner=False,
    )
    ik.kinematics.pose_smooth_passes = 0
    ik.kinematics.rotation_smooth_passes = 0
    ik.kinematics.grasp_close_dwell_s = 0.0
    cond = ConveyorJointConditioner(model_path=URDF, control_hz=15.0)
    seed_q = np.r_[CONFIGS[0][:6], 0.96]
    _, r_belt = cond.pose(seed_q[:6])

    def solve_tip_path(xs, ys, zs, gs):
        poses = np.column_stack([
            xs, ys, zs, np.broadcast_to(r_belt.ravel(), (len(xs), 9)), 1.0 - np.asarray(gs, dtype=np.float64)
        ])
        return ik.actions(poses, seed_q)

    # 1) Mid-air belt approach (Attempt 5 pattern: row 2 dips to +14 mm open, then rows 3..6 jump to +28..+32 mm
    # while closing to 0.00): high-belt guard keeps uncommitted rows wide open (>= 0.95) and preserves prefix.
    z_midair = [0.022, 0.020, 0.014, 0.032, 0.028, 0.025, 0.022, 0.026]
    g_midair = [0.96, 0.96, 0.96, 0.65, 0.29, 0.07, 0.01, 0.01]
    midair_chunk = solve_tip_path(
        np.full(8, 0.46), np.linspace(0.08, 0.03, 8), z_midair, g_midair
    )
    meas_open_belt = midair_chunk[0].copy()
    guarded = cond.condition(midair_chunk, meas_open_belt, prefix_len=2)
    np.testing.assert_array_equal(guarded[:2], midair_chunk[:2])
    assert np.all(guarded[:, 6] >= 0.95)

    # 2) Valid belt grasp + premature lift (closes at c0=3 at z = -22 mm, then tries to lift to -5..+20 mm on
    # rows 4..6 while linear_4310 jaws are still closing, while tracking belt along -y): holds z <= -20 mm over
    # rows 3..6 without breaking belt-tracking (x, y), and flows through checked_chunk.
    z_grasp = [0.008, -0.004, -0.018, -0.022, -0.008, 0.006, 0.020, 0.045]
    g_grasp = [0.97, 0.96, 0.55, 0.08, 0.02, 0.01, 0.01, 0.01]
    y_belt = np.linspace(0.08, 0.01, 8)
    grasp_chunk = solve_tip_path(np.full(8, 0.50), y_belt, z_grasp, g_grasp)
    session = SimpleNamespace(
        predict=lambda **_kw: SimpleNamespace(actions=grasp_chunk.copy()),
        grant=SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)})),
    )
    dwelled, _ = checked_chunk(
        session, {}, grasp_chunk[0], HOLESAW, episode_start=False,
        action_shape=(8, 7), model_label="molmoact2", max_plan_rows=8, joint_conditioner=cond,
    )
    xyz_before = np.array([cond.pose(r[:6])[0] for r in grasp_chunk])
    xyz_after = np.array([cond.pose(r[:6])[0] for r in dwelled])
    assert np.max(xyz_after[3:7, 2]) <= -0.020
    assert np.max(np.linalg.norm(xyz_after[3:7, :2] - xyz_before[3:7, :2], axis=1)) < 0.0015
    assert xyz_after[7, 2] > 0.040  # post-dwell lift at row 7 proceeds unimpeded

    # 3) Reopening / abort over the belt (g rises >= 0.35 after a committed close) is never held down.
    abort_chunk = grasp_chunk.copy()
    abort_chunk[:2, 6] = [0.20, 0.08]
    abort_chunk[2:, 6] = 0.95
    abort_chunk[2:, :6] = midair_chunk[2:, :6]
    aborted = cond.condition(abort_chunk, grasp_chunk[0], prefix_len=2)
    np.testing.assert_array_equal(aborted, abort_chunk)

    # 4) Red-case release & return-swing close (x = 0.29 m < 0.40 m) pass through untouched.
    case_chunk = solve_tip_path(
        np.full(8, 0.29), np.full(8, 0.04), np.linspace(0.02, 0.06, 8),
        [0.95, 0.95, 0.40, 0.02, 0.01, 0.01, 0.01, 0.01],
    )
    np.testing.assert_array_equal(cond.condition(case_chunk, case_chunk[0]), case_chunk)

    # 5) 30 Hz multi-chunk carry of a 52 mm wide saw (stalled meas_g = 0.55) does NOT drop early on the +X case rim
    #    (x = 0.382) or over the +Y bare cardboard box (y = +0.065), and releases cleanly inside (x <= 0.352, y <= 0.018).
    cond30 = ConveyorJointConditioner(model_path=URDF, control_hz=30.0)
    cond30.condition(grasp_chunk, grasp_chunk[0], episode_start=True)
    rim_swing = solve_tip_path(
        np.linspace(0.44, 0.382, 8), np.linspace(0.06, -0.04, 8), np.full(8, 0.07),
        [0.85, 0.90, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
    )
    stalled_state = rim_swing[0].copy()
    stalled_state[6] = 0.55
    for _ in range(7):
        held = cond30.condition(rim_swing, stalled_state, prefix_len=4)
        assert np.all(held[4:, 6] == 0.0)

    cardboard_swing = solve_tip_path(
        np.full(8, 0.330), np.full(8, 0.065), np.full(8, 0.07),
        np.full(8, 0.95),
    )
    stalled_cardboard = cardboard_swing[0].copy()
    stalled_cardboard[6] = 0.55
    held_cb = cond30.condition(cardboard_swing, stalled_cardboard, prefix_len=4)
    assert np.all(held_cb[4:, 6] == 0.0)

    inside_case = solve_tip_path(
        np.full(8, 0.300), np.full(8, -0.060), np.full(8, 0.06),
        np.full(8, 0.95),
    )
    stalled_inside = inside_case[0].copy()
    stalled_inside[6] = 0.55
    released = cond30.condition(inside_case, stalled_inside, prefix_len=4)
    assert np.all(released[4:, 6] >= 0.90)


def test_conveyor_joint_conditioner_guard_step_and_rtc_range_clamp():
    from committed_range import ConveyorJointConditioner, smooth_committed_joint_handoff
    from policy_resolver import build_yam_policy_components

    ik, *_ = build_yam_policy_components(
        "praxis1", {"state_dim": 8, "action_dim": 13, "action_horizon": 24},
        control_hz=15.0, praxis_single_arm=True, enable_joint_conditioner=False,
    )
    ik.kinematics.pose_smooth_passes = 0
    ik.kinematics.rotation_smooth_passes = 0
    ik.kinematics.grasp_close_dwell_s = 0.0
    cond = ConveyorJointConditioner(model_path=URDF, control_hz=15.0)
    cond.reset()
    seed_q = np.r_[CONFIGS[0][:6], 0.96]
    _, r_belt = cond.pose(seed_q[:6])

    def solve_tip_path(xs, ys, zs, gs):
        poses = np.column_stack([
            xs, ys, zs, np.broadcast_to(r_belt.ravel(), (len(xs), 9)), 1.0 - np.asarray(gs, dtype=np.float64)
        ])
        return ik.actions(poses, seed_q)

    # 1) guard_step blocks mid-air belt close (z=+0.006 > 0.002), then slews 0.95 -> 0.35 -> 0.00 once z<=0.002,
    #    and keeps belt_closing=True across a +4 mm contact bounce.
    high_q, trough_q, bounce_q = solve_tip_path(
        [0.50, 0.50, 0.50], [0.05, 0.05, 0.05], [0.006, -0.005, 0.004], [0.0, 0.0, 0.0]
    )
    high_state = np.r_[high_q[:6], 0.95]
    trough_state = np.r_[trough_q[:6], 0.95]
    bounce_state = np.r_[bounce_q[:6], 0.95]
    cmd_close = np.r_[trough_q[:6], 0.0].astype(np.float32)

    assert cond.guard_step(cmd_close, high_state)[6] >= 0.95
    slew1 = cond.guard_step(cmd_close, trough_state)[6]
    assert 0.30 <= slew1 <= 0.40  # 0.95 - 9.0/15.0 = 0.35
    slew2 = cond.guard_step(cmd_close, bounce_state)[6]
    assert slew2 == pytest.approx(0.0, abs=1e-5)

    # 2) post_release_ticks > 0 overrides a closed cmd_row[6] back to >= 0.95 inside the case (< belt_min_x).
    case_q = solve_tip_path([0.29], [-0.08], [0.05], [0.0])[0]
    cond._tls.post_release_ticks = 5
    anti_slingshot = cond.guard_step(np.r_[case_q[:6], 0.10].astype(np.float32), np.r_[case_q[:6], 0.45])
    assert anti_slingshot[6] >= 0.95

    # 3) 15 Hz RTC conditioning (p_len > 0) never pushes uncommitted joints :6 outside the chunk's own range,
    #    and smooth_committed_joint_handoff never extrapolates beyond chunk[:, :6] bounds.
    rtc_chunk = solve_tip_path(
        np.full(8, 0.29), np.full(8, -0.08), np.full(8, 0.010),
        [0.05, 0.05, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
    )
    cond._tls.post_release_ticks = 8
    rtc_out = cond.condition(rtc_chunk, rtc_chunk[0], prefix_len=2, control_hz=15.0)
    lo6 = np.minimum(np.min(rtc_chunk[:, :6], axis=0), rtc_out[1, :6])
    hi6 = np.maximum(np.max(rtc_chunk[:, :6], axis=0), rtc_out[1, :6])
    assert np.all(rtc_out[2:, :6] >= lo6 - 1e-6)
    assert np.all(rtc_out[2:, :6] <= hi6 + 1e-6)

    step_chunk = rtc_chunk.copy()
    step_chunk[2:, :6] += 0.25
    smoothed = smooth_committed_joint_handoff(step_chunk, 2)
    assert np.all(smoothed[2:, :6] >= np.min(step_chunk[:, :6], axis=0) - 1e-6)
    assert np.all(smoothed[2:, :6] <= np.max(step_chunk[:, :6], axis=0) + 1e-6)




