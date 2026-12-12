"""Tool-pose checkpoints driven from their declared semantics alone (declared_tool_poses.py)."""
from pathlib import Path

import numpy as np
import pytest

from declared_tool_poses import DeclaredToolPoses, decode_rotations, encode_rotations

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
JOINTS = [f"joint{i}" for i in range(1, 7)]

# The FLUX 3 Action EE-50 fine-tune's declaration: poses of the tool frame it was trained in, on the pinned
# i2rt YAM description (configs/i2rt_yam_v1.urdf): the gripper link turned 90 degrees about z, at the
# finger joints' midpoint.
HAND = {"urdf_sha256": "5b9ccf966aa353ccf1e82ad6e751b899333fab7c0b4d1071316172201da68c4e",
        "base_link": "base", "link": "gripper", "xyz": [0, 0, 0.0566829], "rpy": [0, 0, np.pi / 2]}
GRIPPER = {"name": "gripper", "kind": "gripper", "width": 1, "open_value": 1, "closed_value": 0}
FLUX_EE50 = {
    "control_rate_hz": 30, "tools": {"hand": HAND},
    "state": [{"name": "tool", "kind": "tool_position", "width": 3, "tool": "hand"},
              {"name": "rotation", "kind": "tool_rotation", "width": 3, "tool": "hand", "encoding": "axis_angle"},
              GRIPPER],
    "action": [{"name": "tool", "kind": "tool_position", "width": 3, "tool": "hand", "reference": "absolute"},
               {"name": "rotation", "kind": "tool_rotation", "width": 6, "tool": "hand", "encoding": "matrix_rows",
                "reference": "absolute"},
               {**GRIPPER, "reference": "absolute"}],
}

# Training poses: the fine-tune's own kinematics (kin/yam_fk.py) at two recorded Holesaw joint states.
TRAINING_POSES = [
    ([-0.08476011, 2.51449609, 1.72549498, -0.08929376, -0.90112638, -0.85578346, 0.95836365],
     [0.48470464, -0.05776855, 0.08994497],
     [[0.87162585, 0.16584866, -0.46126197], [-0.48248363, 0.45630013, -0.74766285],
      [0.08647502, 0.87423361, 0.47774225]]),
    ([-0.11348897, 0.03681239, 0.01049058, -0.0616083, 0.04329747, 0.0257496, 0.00363373],
     [0.05514982, -0.00536674, 0.17210037],
     [[-0.15816969, 0.08320413, -0.98390011], [-0.98717032, -0.03536744, 0.15570453],
      [-0.02184277, 0.99590472, 0.0877307]]),
]


def _poses(semantics=FLUX_EE50, **options):
    return DeclaredToolPoses(semantics, state_dim=7, action_shape=(32, 10), descriptions=[CONFIGS],
                             joint_names=JOINTS, max_joint_step_rad=0.12, **options)


def test_the_declared_tool_frame_reproduces_the_poses_the_checkpoint_was_trained_on():
    poses = _poses()
    for joints, position, rotation in TRAINING_POSES:
        state = poses.state(joints)
        np.testing.assert_allclose(state[:3], position, atol=1e-6)
        np.testing.assert_allclose(decode_rotations(state[None, 3:6], "axis_angle")[0], rotation, atol=1e-6)
        assert state[6] == pytest.approx(joints[6])
        # The Worker's row for that pose solves back to the recorded joints, and they commit as that row.
        row = np.r_[position, np.ravel(rotation)[:6], joints[6]][None]
        solved = poses.actions(row, np.array(joints))
        np.testing.assert_allclose(solved[0], joints, atol=2e-3)
        np.testing.assert_allclose(poses.committed(solved), row, atol=2e-3)


def test_another_robot_description_is_refused():
    other = {**FLUX_EE50, "tools": {"hand": {**HAND, "urdf_sha256": "0" * 64}}}
    with pytest.raises(ValueError, match="no robot description with sha256 0000"):
        _poses(other)


def test_an_inverted_gripper_is_converted_both_ways():
    inverted = {**FLUX_EE50, "state": [*FLUX_EE50["state"][:2], {**GRIPPER, "open_value": 0, "closed_value": 1}],
                "action": [*FLUX_EE50["action"][:2], {**GRIPPER, "open_value": 0, "closed_value": 1,
                                                      "reference": "absolute"}]}
    poses = _poses(inverted)
    joints, position, rotation = TRAINING_POSES[0]
    assert poses.state(joints)[6] == pytest.approx(1 - joints[6])
    row = np.r_[position, np.ravel(rotation)[:6], 0.25][None]
    assert poses.actions(row, np.array(joints))[0, 6] == pytest.approx(0.75)


@pytest.mark.parametrize("encoding, turn", [  # a 90 degree turn about z, written out in each encoding
    ("axis_angle", [0, 0, np.pi / 2]), ("matrix_rows", [0, -1, 0, 1, 0, 0]), ("matrix", [0, -1, 0, 1, 0, 0, 0, 0, 1]),
    ("quaternion_wxyz", [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]), ("quaternion_xyzw", [0, 0, np.sqrt(0.5), np.sqrt(0.5)])])
def test_rotation_encodings(encoding, turn):
    rz = np.array([[[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]])
    np.testing.assert_allclose(encode_rotations(rz, encoding)[0], turn, atol=1e-12)
    np.testing.assert_allclose(decode_rotations(np.array([turn]), encoding), rz, atol=1e-12)


# --- The rollout follows a deployment's own declaration, with no family entry ------------------------------

class _Opened(Exception):
    pass


def _cli(monkeypatch, captured, *argv, semantics=FLUX_EE50):
    """Run managed_rollout's command line against a control plane whose model declares `semantics`."""
    import sys
    from types import SimpleNamespace

    import managed_rollout

    def host(**kwargs):
        captured.update(kwargs)
        raise _Opened

    inspection = {"ioSpec": {"stateDim": 7, "semantics": semantics}}
    reply = SimpleNamespace(raise_for_status=lambda: None, json=lambda: inspection)
    monkeypatch.chdir(CONFIGS.parents[2])
    monkeypatch.setattr(sys, "argv", ["managed_rollout.py", *argv])
    monkeypatch.setattr(managed_rollout, "Orchestral", lambda: SimpleNamespace(
        deployments=SimpleNamespace(get=lambda _: SimpleNamespace(model_id="holesaw-ee50", checkpoint_uri="hf://o/r@1")),
        _http=SimpleNamespace(post=lambda path, json=None, timeout=None: reply, close=lambda: None)))
    monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", host)
    managed_rollout.main()


def test_a_deployment_declaring_tool_poses_takes_the_declared_path_without_a_family_or_flags(monkeypatch):
    import managed_rollout
    from orchestral_session_bridge import DECLARED_ADAPTER

    captured = {}
    with pytest.raises(_Opened):
        _cli(monkeypatch, captured)
    assert captured["policy_adapter"] == DECLARED_ADAPTER and not captured["camera_map"]
    assert captured["instruction"] == managed_rollout.HOLESAW_INSTRUCTION
    with pytest.raises(_Opened):  # a rig may still say which camera feeds which input
        _cli(monkeypatch, captured, "--camera-map", "images.wrist=left,images.left=top,images.right=right")
    assert captured["camera_map"] == {"images.wrist": "left", "images.left": "top", "images.right": "right"}


def test_the_rollout_takes_its_rate_and_converter_from_the_declaration(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import managed_rollout

    class Saved(Exception):
        pass

    saved = {}

    def record(path, settings):
        saved.update(settings)
        raise Saved

    monkeypatch.chdir(CONFIGS.parents[2])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(managed_rollout, "record_settings", record)
    args = SimpleNamespace(policy_family=managed_rollout.DECLARED_FAMILY, control_hz=None, prefetch_lead_steps=None,
                           plan_rows=None, chunk_fusion="splice", fusion_rows=4, shadow=False, instruction="pick",
                           rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None,
                           committed_actions=False, declared=_poses())
    identity = dict(state_dim=7, action_dim=10, action_horizon=32, camera_mapping={"top": "images.left"})
    with pytest.raises(Saved):
        managed_rollout.rollout_joint_policy(None, identity, args)
    assert (saved["control_hz"], saved["plan_rows"], saved["prefetch_lead_steps"]) == (30, 32, 18)
    assert saved["committed_actions"] is False


def test_the_bridge_maps_declared_cameras_by_name_or_from_the_rig_and_takes_the_declared_shapes():
    from orchestral import IOSpec
    from orchestral_session_bridge import DECLARED_ADAPTER, OrchestralBridgeError, OrchestralSessionHost

    # The recording's own camera names map to the rig's cameras by name, as for any model.
    named = IOSpec(cameras={name: (360, 640) for name in ("images.left", "images.middle", "images.right")},
                   state_dim=7, action_shape=(32, 10))
    host = OrchestralSessionHost(deployment_id="m", policy_adapter=DECLARED_ADAPTER)
    host._configure(named)
    assert host.identity["camera_mapping"] == {"left": "images.left", "top": "images.middle", "right": "images.right"}
    assert host.identity["camera_inputs"] == {
        role: {"height": 360, "width": 640, "layout": "HWC"} for role in ("left", "top", "right")
    }
    assert host.prepare_camera("top", np.zeros((480, 640, 3), dtype=np.uint8)).shape == (360, 640, 3)
    spec = IOSpec(cameras={name: (360, 640) for name in ("images.wrist", "images.left", "images.right")},
                  state_dim=7, action_shape=(32, 10))
    cameras = {"images.wrist": "left", "images.left": "top", "images.right": "right"}
    host = OrchestralSessionHost(deployment_id="m", policy_adapter=DECLARED_ADAPTER, camera_map=cameras)
    host._configure(spec)
    assert host.identity["camera_mapping"] == {"left": "images.wrist", "top": "images.left", "right": "images.right"}
    assert (host.identity["state_dim"], host.identity["action_dim"]) == (7, 10)
    with pytest.raises(OrchestralBridgeError, match="its own rig camera"):
        OrchestralSessionHost(deployment_id="m", policy_adapter=DECLARED_ADAPTER,
                              camera_map={**cameras, "images.right": "left"})._configure(spec)


def test_a_declared_worker_without_committed_actions_is_refused_before_any_motion():
    from types import SimpleNamespace

    import managed_rollout

    host = SimpleNamespace(supports_committed_actions=lambda: False,
                           identity={"model_ref": "m", "action_dim": 10, "action_horizon": 32})
    with pytest.raises(SystemExit, match="does not support committed actions"):
        managed_rollout.probe(host, managed_rollout.DECLARED_FAMILY, "pick", committed_actions=True)


def test_sub_stop_leader_rest_poses_project_onto_the_home_bound_without_truncating_the_chunk():
    # Recorded Holesaw rest poses have the GELLO leader arm below joint2 = 0 with wrist compensation in joint4,
    # up to ~21 mm past the follower's -0.05 rad bound, before lifting out of the rest stop.
    leader = _poses(joint_limit_margin_rad=0.5)
    rollout_poses = DeclaredToolPoses(
        FLUX_EE50, state_dim=7, action_shape=(32, 10), descriptions=[CONFIGS], joint_names=JOINTS,
        max_joint_step_rad=0.25, accept_norm=12.0, first_row_max_step_rad=0.5, joint_limit_margin_rad=0.05,
    )
    measured = np.array([0.038, 0.008, 0.012, -0.067, 0.017, 0.160, 0.0])
    rest = np.array([0.0856, -0.1463, 0.0073, -0.2067, 0.0604, 0.1660, 0.0])
    lift = np.array([0.0500, 0.5500, 0.6500, -0.3500, 0.0200, 0.1200, 0.0])
    leader_joints = np.vstack([np.linspace(measured, rest, 16), np.linspace(rest, lift, 16)])
    rows = leader.committed(leader_joints)
    solved = rollout_poses.actions(rows, measured)
    assert solved.shape == (32, 7)
    assert np.all(solved[:, 1] >= -0.05 - 1e-6)
    np.testing.assert_allclose(solved[-1, :6], lift[:6], atol=5e-3)


def test_30hz_rollout_keeps_encoder_lead_unclipped_and_releases_motors_before_recorder_export(tmp_path, monkeypatch):
    import contextlib
    from types import SimpleNamespace

    import launch_yaml_eval_molmoact
    import managed_rollout
    import run_recording

    poses = _poses()
    assert callable(poses.kinematics._least_squares)

    events = []
    captured_mask = {}

    class FakeRecording:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def save(self, *args, **kwargs):
            pass

        def log(self, *args, **kwargs):
            pass

        def disconnect(self):
            events.append("rerun.disconnect")

    @contextlib.contextmanager
    def fake_run_recording(*args, **kwargs):
        try:
            yield SimpleNamespace(attach=lambda session: events.append("recorder.attach"))
        finally:
            events.append("recorder.close")

    def fake_build_env(args, **kwargs):
        events.append("env.open")
        return (SimpleNamespace(
            get_obs=lambda: {
                "front_camera_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
                "joint_positions": np.zeros(14, dtype=np.float32),
            },
            close=lambda: events.append("env.close"),
        ),)

    def fake_run(env, session, mask, **kwargs):
        captured_mask["mask"] = mask
        captured_mask["predict_timeout"] = kwargs.get("predict_timeout")
        captured_mask["max_prediction_failures"] = kwargs.get("max_prediction_failures")
        events.append("loop.interrupt")
        raise KeyboardInterrupt

    import rollout_loop

    monkeypatch.chdir(CONFIGS.parents[2])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr("rerun.RecordingStream", lambda *a, **kw: FakeRecording())
    monkeypatch.setattr(launch_yaml_eval_molmoact, "_build_env", fake_build_env)
    monkeypatch.setattr(run_recording, "recording", fake_run_recording)
    monkeypatch.setattr(managed_rollout, "record_settings", lambda *a, **kw: None)
    monkeypatch.setattr(rollout_loop, "run", fake_run)
    monkeypatch.setattr(
        rollout_loop,
        "RolloutTrace",
        lambda *a, **kw: SimpleNamespace(stop=lambda: events.append("trace.stop")),
    )

    warmup_calls = []

    def fake_predict(*, cameras, state, instruction, episode_start, **kwargs):
        warmup_calls.append(episode_start)
        if len(warmup_calls) == 1:
            raise TimeoutError("stale post-idle DERP socket")
        return SimpleNamespace(actions=poses.committed(np.zeros((32, 7), dtype=np.float32)))

    args = SimpleNamespace(
        policy_family=managed_rollout.DECLARED_FAMILY, control_hz=None, prefetch_lead_steps=None,
        plan_rows=None, chunk_fusion="splice", fusion_rows=4, shadow=False, instruction="pick",
        rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None,
        committed_actions=True, declared=poses,
    )
    identity = dict(state_dim=7, action_dim=10, action_horizon=32, camera_mapping={"top": "images.middle"})
    session = SimpleNamespace(
        grant=SimpleNamespace(io_spec=SimpleNamespace(cameras={"images.middle": (360, 640)})),
        predict=fake_predict,
        new_episode=lambda: events.append("session.new_episode"),
    )
    host = SimpleNamespace(session=session)
    managed_rollout.rollout_joint_policy(host, identity, args)

    mask = captured_mask["mask"]
    measured = np.zeros(14, dtype=np.float32)
    target = measured.copy()
    target[:6] = 0.35  # typical 30 Hz Holesaw command lead over measured encoders
    command = mask.command_target(target, measured)
    np.testing.assert_allclose(command[:6], target[:6], atol=1e-6)
    excessive = measured.copy()
    excessive[0] = 0.9
    assert mask.command_target(excessive, measured)[0] == pytest.approx(0.5)
    assert warmup_calls == [True, True]
    assert captured_mask["predict_timeout"] == pytest.approx(2.5)
    assert captured_mask["max_prediction_failures"] == 3
    assert (events.index("env.open") < events.index("session.new_episode")
            < events.index("recorder.attach") < events.index("loop.interrupt"))
    assert events.index("env.close") < events.index("trace.stop") < events.index("recorder.close")


def test_host_close_aborts_transport_first_when_predict_lock_is_held():
    from types import SimpleNamespace
    from orchestral_session_bridge import OrchestralSessionHost

    order = []
    host = OrchestralSessionHost(deployment_id="dep")
    host._session = SimpleNamespace(
        _predict_lock=SimpleNamespace(locked=lambda: True),
        _transport=SimpleNamespace(close=lambda: order.append("transport.close")),
        close=lambda: order.append("session.close"),
    )
    host.close()
    assert order == ["transport.close", "session.close"]


def test_overhead_gimbal_lock_does_not_wind_up_base_or_wrist_yaw_across_anchor_relative_home_chunks():
    # At YAM's folded home stop (r_xy ~ 0.054 m), joint1 (+Z) and joint5 (-Z) are nearly coaxial, so equal
    # (joint1, joint5) spin cancels tool rotation with only a ~5 cm lever arm. When an anchor-relative EE-50
    # policy predicts ~15 mm idle lateral bias + ~14 mm sub-stop z offset across consecutive waiting chunks,
    # unregularized IK snowballs past +1 rad while gimbal-regularized IK holds home steady and still unfolds
    # cleanly to belt grasp poses.
    def make_rollout_poses(stiffness_m):
        poses = DeclaredToolPoses(
            FLUX_EE50, state_dim=7, action_shape=(32, 10), descriptions=[CONFIGS], joint_names=JOINTS,
            max_joint_step_rad=0.25, accept_norm=12.0, first_row_max_step_rad=0.5, joint_limit_margin_rad=0.05,
        )
        poses.kinematics.gimbal_stiffness_m = stiffness_m
        return poses

    unregularized = make_rollout_poses(0.0)
    regularized = make_rollout_poses(1.9)
    home_q = np.array([-0.0444, 0.0078, 0.0116, -0.0681, -0.0093, -0.0452, 0.9972])
    _, rot_home = regularized._poses(home_q[None])
    home_rot_rows = np.broadcast_to(encode_rotations(rot_home, "matrix_rows"), (32, 6))
    rel_idle = np.linspace([0.0, 0.0, 0.0], [-0.0153, -0.0137, 0.0059], 32)

    def run_idle_chunks(poses):
        q = home_q.copy()
        peak_q0 = peak_q4 = 0.0
        min_q3 = 0.0
        for _ in range(20):
            pos_a, rot_a = poses._poses(q[None])
            abs_pos = rel_idle @ rot_a[0].T + pos_a[0]
            wire = np.column_stack([abs_pos, home_rot_rows, np.full(32, 0.99)])
            solved = poses.actions(wire, q)
            assert solved.shape == (32, 7)
            assert np.all(solved[:, 1] >= -0.05 - 1e-6)
            q = solved[15].copy()
            peak_q0 = max(peak_q0, abs(float(q[0])))
            peak_q4 = max(peak_q4, abs(float(q[4])))
            min_q3 = min(min_q3, float(q[3]))
        return q, peak_q0, peak_q4, min_q3

    _, bad_q0, bad_q4, _ = run_idle_chunks(unregularized)
    assert bad_q0 > 1.0 and bad_q4 > 1.0

    steady_q, good_q0, good_q4, good_q3 = run_idle_chunks(regularized)
    assert good_q0 < 0.03 and good_q4 < 0.08 and good_q3 > -0.12

    # Unfolding from home to the recorded belt grasp pose solves all 32 rows with sub-2mm FK accuracy.
    belt_joints = np.array(TRAINING_POSES[0][0])
    unfold_path = np.linspace(steady_q, belt_joints, 32)
    unfold_wire = regularized.committed(unfold_path)
    unfold_solved = regularized.actions(unfold_wire, steady_q)
    assert unfold_solved.shape == (32, 7)
    fk_end = regularized.state(unfold_solved[-1])[:3]
    assert np.linalg.norm(fk_end - TRAINING_POSES[0][1]) < 2e-3


def test_declared_deployment_accepts_no_committed_actions_opt_out(monkeypatch):
    from types import SimpleNamespace
    import managed_rollout

    seen = {}

    class FakeHost:
        def __init__(self, **kwargs):
            pass

        def open(self):
            return dict(state_dim=7, action_dim=10, action_horizon=32, camera_mapping={"top": "images.middle"})

        def close(self):
            pass

    inspection = {"ioSpec": {"stateDim": 7, "semantics": FLUX_EE50}}
    reply = SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: inspection)
    monkeypatch.chdir(CONFIGS.parents[2])
    monkeypatch.setattr(managed_rollout, "Orchestral", lambda: SimpleNamespace(
        deployments=SimpleNamespace(get=lambda _: SimpleNamespace(model_id="holesaw-ee50", checkpoint_uri="hf://o/r@1")),
        _http=SimpleNamespace(post=lambda path, json=None, timeout=None: reply, close=lambda: None)))
    monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", FakeHost)
    monkeypatch.setattr(managed_rollout, "probe", lambda host, fam, instr, **kw: seen.update(kw))
    monkeypatch.setattr(managed_rollout, "rollout_joint_policy", lambda host, ident, args: seen.setdefault("args_ca", args.committed_actions))

    for argv, expected in ((["--no-committed-actions"], False), ([], True)):
        seen.clear()
        monkeypatch.setattr("sys.argv", ["managed_rollout.py", *argv])
        managed_rollout.main()
        assert seen["committed_actions"] is expected and seen["args_ca"] is expected


def test_no_committed_actions_declared_rollout_defaults_to_crossfade_and_500ms_prefetch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import managed_rollout

    class Saved(Exception):
        pass

    saved = {}

    def record(path, settings):
        saved.update(settings)
        raise Saved

    monkeypatch.chdir(CONFIGS.parents[2])
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(managed_rollout, "record_settings", record)
    identity = dict(state_dim=7, action_dim=10, action_horizon=32, camera_mapping={"top": "images.middle"})
    args = SimpleNamespace(
        policy_family=managed_rollout.DECLARED_FAMILY, control_hz=None, prefetch_lead_steps=None,
        plan_rows=None, chunk_fusion=None, fusion_rows=None, shadow=False, instruction="pick",
        rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None,
        committed_actions=False, no_committed_actions=True,
        declared=managed_rollout.holesaw_declared_poses(FLUX_EE50, identity),
    )
    with pytest.raises(Saved):
        managed_rollout.rollout_joint_policy(None, identity, args)
    assert (
        saved["chunk_fusion"], saved["fusion_rows"], saved["prefetch_lead_steps"], saved["plan_rows"]
    ) == ("crossfade", 6, 15, 28)

    # Committed/spliced declared runs keep the full 32-row chunk and 0.6 s (18-row) lead.
    saved.clear()
    rtc_args = SimpleNamespace(
        policy_family=managed_rollout.DECLARED_FAMILY, control_hz=None, prefetch_lead_steps=None,
        plan_rows=None, chunk_fusion=None, fusion_rows=None, shadow=False, instruction="pick",
        rrd=tmp_path / "run_rtc.rrd", deployment="d", seconds=30, noise_seed=None,
        committed_actions=True, no_committed_actions=False,
        declared=managed_rollout.holesaw_declared_poses(FLUX_EE50, identity),
    )
    with pytest.raises(Saved):
        managed_rollout.rollout_joint_policy(None, identity, rtc_args)
    assert (
        saved["chunk_fusion"], saved["fusion_rows"], saved["prefetch_lead_steps"], saved["plan_rows"]
    ) == ("splice", 4, 18, 32)


def test_holesaw_declared_poses_guards_camera_pole_and_overhead_singularity():
    import managed_rollout

    identity = dict(state_dim=7, action_dim=10, action_horizon=32)
    poses = managed_rollout.holesaw_declared_poses(FLUX_EE50, identity)
    start = np.array([-0.125, 1.413, 0.453, 0.132, -0.504, -1.271, 0.02])
    # Retract sweep crossing x <= 0 toward the overhead camera mast at (x ~ 0.00, y ~ +0.22, z ~ 0.41).
    pos = np.linspace([0.14, -0.04, 0.18], [-0.10, 0.27, 0.41], 32)
    angles = np.linspace(-0.15, 1.55, 32)
    _, rot0 = poses._poses(start[None])
    rots = np.array([
        np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]) @ rot0[0]
        for a in angles
    ])
    wire = np.column_stack([pos, encode_rotations(rots, "matrix_rows"), np.full(32, 0.05)])
    solved = poses.smooth_trajectory(poses.actions(wire, start))
    assert solved.shape == (32, 7)
    assert np.all(solved[:, 0] >= -0.80 - 1e-6) and np.all(solved[:, 0] <= 0.72 + 1e-6)
    assert np.max(np.abs(np.diff(solved[:, :6], axis=0))) <= 0.16 + 1e-6

    kin = poses.kinematics
    data = kin._mj.MjData(kin.model)
    pole_xy = np.array([0.00, 0.22])
    for row in solved:
        data.qpos[kin.qpos] = row[:6]
        kin._mj.mj_kinematics(kin.model, data)
        for body_id in (4, 5, 6, 7, 10):
            if data.xpos[body_id, 2] > 0.08:
                assert np.linalg.norm(data.xpos[body_id, :2] - pole_xy) > 0.12


def test_ee50_stage_404_inspect_falls_back_to_bundled_semantics_and_auto_crossfades_non_rtc_worker(monkeypatch):
    from types import SimpleNamespace
    import managed_rollout

    seen = {}

    class FakeNonRtcHost:
        def __init__(self, **kwargs):
            seen["host_kwargs"] = kwargs
            self.identity = dict(state_dim=7, action_dim=10, action_horizon=32, camera_mapping={"top": "images.middle"})
            self._session = SimpleNamespace(grant=SimpleNamespace(io_spec=SimpleNamespace(semantics=FLUX_EE50)))

        def open(self):
            return dict(self.identity)

        def supports_committed_actions(self):
            return False

        def close(self):
            pass

    reply_404 = SimpleNamespace(
        status_code=404,
        headers={"content-type": "application/json"},
        text='{"message":"Model family not found"}',
        raise_for_status=lambda: None,
        json=lambda: {"message": "Model family not found"},
    )
    monkeypatch.chdir(CONFIGS.parents[2])
    monkeypatch.setattr(managed_rollout, "Orchestral", lambda: SimpleNamespace(
        deployments=SimpleNamespace(get=lambda _: SimpleNamespace(
            model_id="flux3-action-hol-1fbd7f",
            checkpoint_uri="hf://orchestrallabs/flux3-action-holesaw-yam-ee50@9d240932",
        )),
        _http=SimpleNamespace(post=lambda path, json=None, timeout=None: reply_404, close=lambda: None),
    ))
    monkeypatch.setattr("orchestral_session_bridge.OrchestralSessionHost", FakeNonRtcHost)
    monkeypatch.setattr(managed_rollout, "probe", lambda host, fam, instr, **kw: seen.update(fam=fam, **kw))
    monkeypatch.setattr(
        managed_rollout, "rollout_joint_policy",
        lambda host, ident, args: seen.update(
            ca=args.committed_actions, fusion=args.chunk_fusion, frows=args.fusion_rows,
        ),
    )
    monkeypatch.setattr("sys.argv", ["managed_rollout.py", "--deployment", "flux3-ee50-cfg1"])
    managed_rollout.main()
    assert seen["fam"] == managed_rollout.DECLARED_FAMILY
    assert seen["committed_actions"] is False and seen["ca"] is False
    assert (seen["fusion"], seen["frows"]) == ("crossfade", 6)


def test_holesaw_declared_poses_applies_conveyor_nyquist_filter_and_belt_trough_dwell_to_verne_30hz():
    import json
    import managed_rollout

    verne_sem = json.loads((CONFIGS / "verne_holesaw_semantics.json").read_text())
    identity = dict(state_dim=17, action_dim=30, action_horizon=32)
    poses = managed_rollout.holesaw_declared_poses(verne_sem, identity)
    ee50_poses = managed_rollout.holesaw_declared_poses(FLUX_EE50, dict(state_dim=7, action_dim=10, action_horizon=32))
    assert poses._forward_z_sign == 1.0 and ee50_poses._forward_z_sign == -1.0
    assert poses.kinematics.pose_smooth_passes == 1
    assert poses.kinematics.grasp_close_dwell_s == pytest.approx(0.20)
    assert poses.kinematics._effective_dwell_rows() == 6

    # Build a physically reachable belt grasp dive via FK where jaws close at row 8 and the unconditioned
    # chunk prematurely lifts by ~85 mm across rows 9..14 while closing.
    hover_q = np.array([0.05, 1.85, 1.50, -0.50, 0.0, 0.0, 1.0], dtype=np.float64)
    trough_q = np.array([0.05, 2.20, 1.50, -0.50, 0.0, 0.0, 0.0], dtype=np.float64)
    lift_q = np.array([0.05, 2.00, 1.50, -0.50, 0.0, 0.0, 0.0], dtype=np.float64)
    joint_traj = np.vstack([
        np.linspace(hover_q, trough_q, 9),
        np.linspace(lift_q, hover_q, 23),
    ])
    joint_traj[:8, 6] = 1.0
    joint_traj[8:, 6] = 0.0
    wire = poses.committed(joint_traj)
    assert wire.shape == (32, 30)
    raw_pos, _ = poses._poses(joint_traj)
    assert float(raw_pos[8, 2]) < 0.020
    assert float(raw_pos[9, 2]) - float(raw_pos[8, 2]) > 0.060

    solved = poses.actions(wire, hover_q)
    assert solved.shape == (32, 7)
    fk_pos, _ = poses._poses(solved)
    # Rows 8..14 (6-tick = 200 ms dwell at 30 Hz) hold flat at the smoothed trough instead of lifting to raw_pos[9:].
    np.testing.assert_allclose(fk_pos[8:15, 2], fk_pos[8, 2], atol=1e-3)
    assert np.max(fk_pos[8:15, 2]) < float(raw_pos[9, 2]) - 0.050


def test_flux_ee50_declared_poses_resolves_fingertip_offset_and_holds_belt_trough_dwell():
    import managed_rollout

    ee50_poses = managed_rollout.holesaw_declared_poses(
        FLUX_EE50, dict(state_dim=7, action_dim=10, action_horizon=32)
    )
    # i2rt_yam_v1.urdf has no grasp_site link (-Z of gripper points along tip_left/tip_right, and declared_tool sits
    # at +0.0566829 behind gripper), so the physical fingertip grasp center is -0.1913829 m along tool Z.
    np.testing.assert_allclose(
        ee50_poses.kinematics._fingertip_offset_in_tool,
        [0.0, 0.0, -(0.0566829 + 0.1347)],
        atol=1e-5,
    )

    hover_q = np.array([0.05, 1.85, 1.50, -0.50, 0.0, 0.0, 1.0], dtype=np.float64)
    trough_q = np.array([0.05, 2.20, 1.50, -0.50, 0.0, 0.0, 0.0], dtype=np.float64)
    lift_q = np.array([0.05, 2.00, 1.50, -0.50, 0.0, 0.0, 0.0], dtype=np.float64)
    joint_traj = np.vstack([
        np.linspace(hover_q, trough_q, 9),
        np.linspace(lift_q, hover_q, 23),
    ])
    joint_traj[:8, 6] = 1.0
    joint_traj[8:, 6] = 0.0
    wire = ee50_poses.committed(joint_traj)
    raw_pos, _ = ee50_poses._poses(joint_traj)
    # Declared tool Z stays ~0.10-0.19 m (> 0.035 m), while physical fingertip Z dips below 0.02 m on the belt.
    assert float(raw_pos[8, 2]) > 0.080
    solved = ee50_poses.actions(wire, hover_q)
    assert solved.shape == (32, 7)
    fk_pos, fk_rot = ee50_poses._poses(solved)
    tip_z = (fk_pos + np.einsum("nij,j->ni", fk_rot, ee50_poses.kinematics._fingertip_offset_in_tool))[:, 2]
    np.testing.assert_allclose(tip_z[8:15], tip_z[8], atol=2e-3)
    assert float(np.max(fk_pos[8:15, 2])) < float(raw_pos[9, 2]) - 0.045


def test_holesaw_sim_env_has_clean_sdk_boundary_and_connects_via_build_env(monkeypatch, tmp_path):
    import ast
    from types import SimpleNamespace
    import holesaw_sim_eval as hse
    import holesaw_sim_env
    from launch_yaml_eval_molmoact import _build_env

    SimHost = hse._import_sim_host()
    source_tree = ast.parse(Path(holesaw_sim_env.__file__).read_text(encoding="utf-8"))
    imported_roots = {
        (node.module.split(".")[0] if isinstance(node, ast.ImportFrom) and node.module else alias.name.split(".")[0])
        for node in ast.walk(source_tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in (node.names if isinstance(node, ast.Import) else [SimpleNamespace(name="")])
    }
    assert imported_roots.isdisjoint({"orchestral", "managed_rollout", "rollout_loop", "declared_tool_poses", "chunk_fusion"})

    sim_env = holesaw_sim_env.HolesawSimEnv(max_seconds=2.0, cameras=("top", "left"))
    first_obs = sim_env.reset(seed=0)
    sock_path = tmp_path / "robot.sock"
    sim_host = SimHost(
        sim_env,
        first_observation=first_obs,
        control_hz=sim_env.control_hz,
        action_dim=sim_env.action_dim,
        hold_action=lambda last: sim_env.realtime_hold_action(last, sim_env.action_dim),
        max_ticks=8,
        socket_path=str(sock_path),
    )
    sim_host.start()
    captured_roles = []
    monkeypatch.setenv("ORCHESTRAL_REALTIME_ROBOT_SOCKET", str(sock_path))
    env, *_ = _build_env(
        SimpleNamespace(
            config_path=CONFIGS / "pi05_holesaw_conveyor_left.yaml",
            right_config_path=CONFIGS / "yam_deployment_right.yaml",
            control_hz=30,
            max_steps=None,
        ),
        camera_frame_callback=lambda role, frame, ts: captured_roles.append((role, frame.shape)),
    )
    try:
        # Connect-time `info` leaves the simulator clock paused for warmup.
        assert sim_host.clock_start is None
        assert env.initial_joint_positions().shape == (14,)
        env.align_tick()
        assert sim_host.clock_start is not None
        obs = env.get_obs()
        assert obs["joint_positions"].shape == (14,)
        assert obs["front_camera_rgb"].shape == (480, 640, 3)
        assert obs["left_camera_rgb"].shape == (480, 640, 3)
        assert ("top", (480, 640, 3)) in captured_roles
        env.step_command_only(obs["joint_positions"])
    finally:
        env.close()
        metrics = sim_host.stop()
        sim_env.close()
    assert metrics["actions_received"] >= 1


def test_holesaw_sim_eval_realtime_mode_uses_orchestral_sim_host_and_delay_model(monkeypatch):
    from types import SimpleNamespace
    import holesaw_sim_eval as hse
    import managed_rollout
    import orchestral_session_bridge as osb

    hse._import_sim_host()
    ee50_poses = managed_rollout.holesaw_declared_poses(
        FLUX_EE50, dict(state_dim=7, action_dim=10, action_horizon=32)
    )
    home_wire = ee50_poses.committed(np.tile(hse.POLICY_HOME_Q7, (32, 1)))

    class _FakeFluxHost:
        def __init__(self, **kwargs):
            self.session = SimpleNamespace(
                grant=SimpleNamespace(io_spec=SimpleNamespace(cameras={"images.middle": (224, 224)})),
                predict=lambda **pkw: SimpleNamespace(actions=home_wire.copy()),
                new_episode=lambda: None,
            )

        def open(self):
            return dict(state_dim=7, action_dim=10, action_horizon=32, camera_mapping={"top": "images.middle"})

        def supports_committed_actions(self):
            return False

        def begin_episode(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(osb, "OrchestralDirectHost", _FakeFluxHost)
    res = hse.run_policy_simulation(
        grant=CONFIGS / "flux3_ee50_semantics.json",
        semantics_path=CONFIGS / "flux3_ee50_semantics.json",
        max_seconds=2.5,
        clock_mode="realtime",
        predict_delay="base=280ms,std=10ms,cap=320ms",
    )
    rt = res["realtime"]
    assert rt is not None and rt["clock_started"] is True
    assert rt["realtime_factor"] > 0.90
    assert rt["overwritten_actions"] <= 5
    assert res["lead_steps"] == 15
    assert res["chunks_requested"] >= 3


def test_semantics_presets_and_realtime_rtc_sim_host(monkeypatch):
    from types import SimpleNamespace
    import holesaw_sim_eval as hse
    import managed_rollout
    import orchestral_session_bridge as osb
    from orchestral.core.io_semantics import check as check_io_semantics, read as read_io_semantics
    from policy_resolver import extract_semantics_contract, list_semantics_presets

    presets = list_semantics_presets()
    assert {
        "yam_single_joints_15hz",
        "yam_single_joints_30hz",
        "yam_dexmal_legacy_pi",
        "yam_dw05",
        "yam_gr00t",
        "yam_parked_right_14d_30hz",
        "yam_praxis1_single_arm",
        "yam_praxis1_recipe_bimanual",
        "yam_praxis1_swapped_bimanual",
        "yam_verne_15hz",
        "yam_rho",
        "flux3_ee50",
        "verne_holesaw",
    }.issubset(presets)
    for name, sem in presets.items():
        state_dim = sum(int(s["width"]) for s in sem["state"])
        action_dim = sum(int(s["width"]) for s in sem["action"])
        if name == "verne_holesaw":
            assert read_io_semantics(sem, state_dim=state_dim, action_shape=(16, action_dim)) is not None
        else:
            check_io_semantics(sem, state_dim=state_dim, action_shape=(16, action_dim))

    rho_poses = managed_rollout.holesaw_declared_poses(
        presets["yam_rho"], dict(state_dim=8, action_dim=8, action_horizon=32)
    )
    assert rho_poses.camera_fit == "pad"
    assert extract_semantics_contract(presets["yam_dw05"], family="dw05")["gripper_target_kind"] == "stalled_aperture"
    assert extract_semantics_contract(presets["yam_dexmal_legacy_pi"], family="dexmal")["joint1_offset"] == pytest.approx(np.pi)
    assert extract_semantics_contract(presets["yam_gr00t"], family="gr00t")["committed_gripper_range"] == (0.0, 0.95)

    hse._import_sim_host()
    home_wire = rho_poses.committed(np.tile(hse.POLICY_HOME_Q7, (32, 1)))
    seen_prefixes = []

    class _FakeRtcRhoHost:
        def __init__(self, **kwargs):
            def _predict(**pkw):
                out = home_wire.copy()
                prefix = pkw.get("committed_actions")
                if prefix is not None:
                    seen_prefixes.append(prefix.shape)
                    out[: len(prefix)] = prefix
                return SimpleNamespace(actions=out)

            self.session = SimpleNamespace(
                grant=SimpleNamespace(io_spec=SimpleNamespace(cameras={"observation.image.0": (256, 256)})),
                predict=_predict,
                new_episode=lambda: None,
            )

        def open(self):
            return dict(state_dim=8, action_dim=8, action_horizon=32, camera_mapping={"top": "observation.image.0"})

        def supports_committed_actions(self):
            return True

        def begin_episode(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(osb, "OrchestralDirectHost", _FakeRtcRhoHost)
    res = hse.run_policy_simulation(
        grant=CONFIGS / "semantics" / "yam_rho.json",
        semantics_path=CONFIGS / "semantics" / "yam_rho.json",
        max_seconds=2.0,
        clock_mode="realtime",
        predict_delay="base=120ms,std=5ms,cap=140ms",
    )
    assert res["committed_actions"] is True
    assert res["lead_steps"] == 18
    assert len(seen_prefixes) >= 1
    assert res["realtime"]["clock_started"] is True
    assert res["realtime"]["overwritten_actions"] <= 1


