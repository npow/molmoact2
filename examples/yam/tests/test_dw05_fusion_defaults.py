"""DW05 joins chunks with crossfade (the chunk takes effect on arrival), holds the gripper against opening for 4 slots,
and overdrives state-space gripper predictions at motor command time so grasped hole saws do not slip out."""
from concurrent.futures import Future
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gripper_aperture import command_gripper_aperture
import managed_rollout

YAM = Path(__file__).resolve().parents[1]


def test_only_dw05_fuses_by_default_and_committed_actions_always_splice():
    assert managed_rollout.CHUNK_FUSION_DEFAULTS == {"dw05": "crossfade", "rho": "crossfade"}
    assert managed_rollout.default_chunk_fusion("dw05", committed=False) == "crossfade"
    assert managed_rollout.default_chunk_fusion("rho", committed=False) == "crossfade"
    assert managed_rollout.default_chunk_fusion("dw05", committed=True) == "splice"
    assert managed_rollout.default_chunk_fusion("rho", committed=True) == "splice"
    for family in ("dreamzero", "fastwam", "aw0", "gr00t", "pi05", "longwam", "praxis1"):
        assert managed_rollout.default_chunk_fusion(family, committed=False) == "splice"


def test_dw05_holds_the_gripper_against_premature_opening():
    assert managed_rollout.HOLD_GRIPPER_ROWS["dw05"] == 4
    assert managed_rollout.HOLD_GRIPPER_ROWS["dexmal"] == 4
    assert managed_rollout.HOLD_GRIPPER_ROWS["praxis1"] == 3
    assert "declared" not in managed_rollout.HOLD_GRIPPER_ROWS


@pytest.mark.parametrize("family, requested, expected", [
    ("dw05", None, "crossfade"),
    ("dw05", "rail", "rail"),       # an explicit flag always wins
    ("dw05", "splice", "splice"),
    ("fastwam", None, "splice"),
])
def test_the_rollout_resolves_the_chunk_fusion_default(family, requested, expected, tmp_path, monkeypatch):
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
                           chunk_fusion=requested, fusion_rows=4, shadow=False,
                           no_committed_actions=(family == "dw05"),
                           instruction="go", rrd=tmp_path / "run.rrd", deployment="d", seconds=30, noise_seed=None)
    identity = dict(state_dim=7, action_dim=7, action_horizon=32, camera_mapping={"top": "a", "left": "b"})
    with pytest.raises(SettingsSaved):
        managed_rollout.rollout_joint_policy(None, identity, args)
    assert saved["chunk_fusion"] == expected


def test_dw05_holesaw_deployment_defaults_to_crossfade_and_opts_in_to_committed(tmp_path, monkeypatch):
    def run_cli(argv):
        saved = {}

        class Stop(Exception):
            pass

        monkeypatch.chdir(YAM.parents[1])
        monkeypatch.setattr("builtins.input", lambda _: "")
        monkeypatch.setattr(sys, "argv", ["managed_rollout.py", "--deployment", "hs-dw05", *argv])
        monkeypatch.setattr(
            managed_rollout,
            "Orchestral",
            lambda: SimpleNamespace(
                deployments=SimpleNamespace(
                    get=lambda _: SimpleNamespace(
                        model_id="dw05-yam-holesaw-675b8a",
                        checkpoint_uri="hf://orchestrallabs/dw05-yam-holesaw-conveyor-2cam",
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
                self.identity = dict(state_dim=7, action_dim=7, action_horizon=32, camera_mapping={"top": "a", "left": "b"})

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
    assert default_settings["prefetch_lead_steps"] == 3
    assert default_settings["plan_rows"] == 12

    fallback_settings = run_cli(["--no-committed-actions"])
    assert fallback_settings["committed_actions"] is False
    assert fallback_settings["chunk_fusion"] == "crossfade"
    assert fallback_settings["fusion_rows"] == 3
    assert fallback_settings["prefetch_lead_steps"] == 4


def test_dw05_state_gripper_overdrive_squeezes_grasped_widths_without_early_slam_or_open_push():
    # Real-robot narrow (~0.18), medium (~0.24), and wide (~0.37, plus 0.48 mid-swing ripples) stalled widths all
    # command full 0.0 closure, and 0.55 wide sim cylinders still get +0.24 squeeze (~1.2 rad on DaMiao 4310).
    assert command_gripper_aperture(0.18, "dw05") == pytest.approx(0.0)
    assert command_gripper_aperture(0.24, "dw05") == pytest.approx(0.0)
    assert command_gripper_aperture(0.37, "dw05") == pytest.approx(0.0)
    assert command_gripper_aperture(0.48, "dw05") == pytest.approx(0.0)
    assert command_gripper_aperture(0.48, "other", target_kind="stalled_aperture") == pytest.approx(0.0)
    assert command_gripper_aperture(0.55, "dw05") == pytest.approx(0.31, abs=1e-6)
    assert command_gripper_aperture(0.48, "dw05", target_kind="command") == pytest.approx(0.48)
    # Dexmal dm05 trained on leader action commands (q50 = 0.0), not follower qpos, so it passes through untouched.
    assert command_gripper_aperture(0.48, "dexmal") == pytest.approx(0.48)
    # Pre-grasp descent >= 0.62 stays exact so the jaws straddle incoming cylinders instead of slamming shut early.
    grid = np.linspace(0.0, 1.0, 201, dtype=np.float32)
    mapped = command_gripper_aperture(grid, "dw05")
    assert mapped.dtype == np.float32
    assert np.all(np.diff(mapped) >= -1e-6)  # monotonically non-decreasing
    assert np.all(mapped <= grid + 1e-6)     # never pushes open wider than predicted
    np.testing.assert_allclose(mapped[grid >= 0.62], grid[grid >= 0.62], atol=1e-6)
    # Other families pass through untouched.
    for other in ("molmoact2", "gr00t", "fastwam", "rho", "praxis1"):
        np.testing.assert_array_equal(command_gripper_aperture(grid, other), grid)


def test_rollout_loop_overdrives_dw05_motor_gripper_without_mutating_committed_prefix(monkeypatch):
    import rollout_loop

    class InlinePredictor:
        def __init__(self, **_):
            pass

        def submit(self, fn, *args, **kwargs):
            fut = Future()
            fut.set_result(fn(*args, **kwargs))
            return fut

        def shutdown(self, **_):
            pass

    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", InlinePredictor)
    now = [0.0]
    monkeypatch.setattr(rollout_loop.time, "monotonic", lambda: (now.__setitem__(0, now[0] + 0.001) or now[0]))
    monkeypatch.setattr(rollout_loop.time, "sleep", lambda s: now.__setitem__(0, now[0] + max(0.0, s)))

    seen_committed = []
    commands_sent = []

    class Env:
        def get_obs(self):
            return {
                "front_camera_rgb": np.zeros((8, 8, 3), dtype=np.uint8),
                "joint_positions": np.array([0.0] * 6 + [0.24] + [0.0] * 7, dtype=np.float32),
            }

        def get_robot_state(self):
            return {"joint_positions": np.array([0.0] * 6 + [0.24] + [0.0] * 7, dtype=np.float32)}

        def step_command_only(self, cmd, wait=False):
            commands_sent.append(np.asarray(cmd, dtype=np.float32).copy())

    class Mask:
        def validate_state(self, state, name=""):
            return np.asarray(state, dtype=np.float32)

        def command_target(self, target, measured):
            return np.asarray(target, dtype=np.float32).copy()

    class Session:
        grant = SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)}))

        def predict(self, *, cameras, state, instruction, episode_start, committed_actions=None, **sensors):
            seen_committed.append(None if committed_actions is None else committed_actions.copy())
            chunk = np.zeros((16, 7), dtype=np.float32)
            chunk[:, 6] = 0.24  # DW05 predicting stalled hole-saw width 0.24
            if committed_actions is not None:
                chunk[:len(committed_actions)] = committed_actions
            return SimpleNamespace(actions=chunk)

    rollout_loop.run(
        Env(), Session(), Mask(), seconds=0.5, instruction="go", shadow=False,
        camera_bindings={"top": "front_camera_rgb"}, history_offsets=(),
        control_hz=15, action_shape=(16, 7), model_label="dw05",
        max_plan_rows=6, lead_steps=3, chunk_fusion="splice", committed_actions=True,
    )
    assert len(commands_sent) >= 6
    # Physical gripper motor receives 0.0 (full clamping torque) instead of stalled 0.24...
    assert all(cmd[6] == pytest.approx(0.0) for cmd in commands_sent)
    # ...while committed_actions sent to DW05 Worker stays in DW05's native 0.24 state space without prefix drops.
    non_empty = [c for c in seen_committed if c is not None]
    assert len(non_empty) >= 1
    assert all(np.allclose(c[:, 6], 0.24) for c in non_empty)
