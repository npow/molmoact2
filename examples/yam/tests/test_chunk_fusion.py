"""Regressions for joining successive action chunks into one command stream."""
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from chunk_fusion import MODES, ChunkPlan


def ramp(start, rows=16, step=0.01, gripper=0.0):
    """A chunk whose six joints all move `step` per row from `start`."""
    chunk = np.empty((rows, 7), dtype=np.float32)
    chunk[:, :6] = (start + step * np.arange(rows))[:, None]
    chunk[:, 6] = gripper
    return chunk


def drain(plan):
    rows = []
    while plan:
        rows.append(plan.pop())
    return rows


def run_stream(mode, offset, *, blend_rows=4):
    """Command 8 rows of one chunk, then add a second that disagrees with it by `offset`."""
    plan = ChunkPlan(mode, blend_rows=blend_rows)
    plan.add(ramp(0.0), 0)
    sent = [plan.pop()[1] for _ in range(8)]
    plan.add(ramp(0.08 + offset, gripper=1.0), 8)
    return np.array(sent + [row for _, row in drain(plan)])


def test_splice_appends_the_new_chunk_after_the_queued_rows():
    plan = ChunkPlan("splice")
    assert plan.add(ramp(0.0), 0) == 0
    for _ in range(8):
        plan.pop()
    # Requested with 8 rows queued, and added once those rows have been commanded.
    request_slot = plan.slot
    for _ in range(8):
        plan.pop()
    assert plan.add(ramp(1.0), request_slot) == 8
    assert [index for index, _ in drain(plan)] == list(range(8, 16))


def test_rows_for_slots_already_commanded_are_discarded():
    plan = ChunkPlan("crossfade")
    plan.add(ramp(0.0), 0)
    for _ in range(3):
        plan.pop()
    assert plan.add(ramp(0.0), 0) == 3
    assert plan.add(ramp(0.0, rows=3), 0) is None


@pytest.mark.parametrize("mode", MODES)
def test_agreeing_chunks_give_the_same_stream_in_every_mode(mode):
    stream = run_stream(mode, offset=0.0)
    np.testing.assert_allclose(stream[:, 0], 0.01 * np.arange(len(stream)), atol=1e-5)


@pytest.mark.parametrize("mode", ["crossfade", "ensemble", "rail"])
def test_fusing_modes_shrink_the_step_onto_a_disagreeing_chunk(mode):
    offset = 0.3
    largest_step = np.abs(np.diff(run_stream(mode, offset)[:, 0])).max()
    assert largest_step < 0.6 * offset


@pytest.mark.parametrize("mode", ["crossfade", "rail"])
def test_ramped_modes_end_on_the_new_chunk(mode):
    stream = run_stream(mode, offset=0.3, blend_rows=4)
    expected = 0.38 + 0.01 * np.arange(16)
    # Slots 8..11 are the ramp; from slot 12 on the stream is the new chunk.
    np.testing.assert_allclose(stream[12:, 0], expected[4:], atol=1e-4)


def test_ensemble_averages_every_prediction_for_a_slot():
    stream = run_stream("ensemble", offset=0.3)
    # Two predictions cover slots 8..15, nearly equally weighted; one covers slots 16 on.
    np.testing.assert_allclose(stream[8:16, 0], 0.01 * np.arange(8, 16) + 0.15, atol=1e-3)
    np.testing.assert_allclose(stream[16:, 0], 0.38 + 0.01 * np.arange(8, 16), atol=1e-5)


def test_rail_replaces_a_noisy_chunk_with_its_cubic_fit():
    noisy = ramp(0.0)
    noisy[:, :6] += np.random.default_rng(0).normal(0, 0.02, (16, 6)).astype(np.float32)
    plan = ChunkPlan("rail")
    plan.add(noisy, 0)
    smooth = np.array([row for _, row in drain(plan)])
    assert np.abs(np.diff(smooth[:, :6], n=2, axis=0)).max() < 0.25 * np.abs(np.diff(noisy[:, :6], n=2, axis=0)).max()


def test_rail_bridge_keeps_velocity_continuous():
    stream = run_stream("rail", offset=0.3, blend_rows=6)[:, 0]
    acceleration = np.abs(np.diff(stream, n=2))
    # A hard splice would show the whole 0.3 rad offset as one acceleration spike.
    assert acceleration.max() < 0.1


@pytest.mark.parametrize("mode", ["crossfade", "ensemble", "rail"])
def test_gripper_follows_the_newest_chunk(mode):
    stream = run_stream(mode, offset=0.3)
    np.testing.assert_array_equal(stream[:8, 6], 0.0)
    np.testing.assert_array_equal(stream[8:, 6], 1.0)


class _Session:
    """Returns chunks anchored on the state it is given, like the YAM joint checkpoints."""

    grant = SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)}))

    def __init__(self):
        self.requests = []
        self.observations = []

    def observe(self, *, cameras, state, instruction):
        self.observations.append(cameras["top"][0, 0, 0])

    def predict(self, *, cameras, state, instruction, episode_start, committed_actions=None, **sensors):
        self.observe(cameras=cameras, state=state, instruction=instruction)
        self.requests.append((episode_start, committed_actions, sensors))
        chunk = np.tile(np.asarray(state, dtype=np.float32), (16, 1))
        chunk[:, :6] += 0.01 * np.arange(16)[:, None]
        if committed_actions is not None:
            n = len(committed_actions)
            chunk[:n] = committed_actions
            chunk[n:] = committed_actions[-1]
            chunk[n:, :6] += 0.01 * np.arange(1, len(chunk) - n + 1)[:, None]
        return SimpleNamespace(actions=chunk)


class _Env:
    def __init__(self):
        self.position = np.zeros(14, dtype=np.float32)
        self.commands = []
        self.frame = 0

    def get_obs(self):
        frame = np.full((4, 4, 3), self.frame % 256, dtype=np.uint8)
        self.frame += 1
        return {"joint_positions": self.position.copy(), "front_camera_rgb": frame}

    def get_robot_state(self):
        return {"joint_positions": self.position.copy()}

    def step_command_only(self, command, wait=False):
        self.position = np.asarray(command, dtype=np.float32).copy()
        self.commands.append(self.position[:7].copy())


class _Mask:
    def validate_state(self, state, name):
        return np.asarray(state, dtype=np.float32)

    def command_target(self, target, measured):
        return target


class _InlinePredictor:
    """Finishes each prediction before the loop's next tick, so a run is deterministic."""

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, function, *args, **kwargs):
        future = Future()
        future.set_result(function(*args, **kwargs))
        return future

    def shutdown(self, **kwargs):
        pass


@pytest.mark.parametrize("mode", MODES)
def test_rollout_loop_commands_a_continuous_stream(mode, monkeypatch):
    rollout_loop = pytest.importorskip("rollout_loop")
    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _InlinePredictor)
    clock = iter(np.arange(0, 1000, 0.001))
    monkeypatch.setattr(rollout_loop.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(rollout_loop.time, "sleep", lambda seconds: None)
    env = _Env()
    rollout_loop.run(env, _Session(), _Mask(), seconds=0.5, instruction="go", shadow=False,
                      camera_bindings={"top": "front_camera_rgb"}, history_offsets=(),
                      chunk_fusion=mode, lead_steps=4)
    commands = np.array(env.commands)
    assert len(commands) > 40
    steps = np.diff(commands[:, 0])
    assert steps.min() > -1e-4 and steps.max() < 0.03


@pytest.mark.parametrize("bimanual,stateful", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("noise_seed", [None, 0])
def test_rollout_commits_the_queued_targets_before_appending_a_suffix(bimanual, stateful, noise_seed, monkeypatch):
    rollout_loop = pytest.importorskip("rollout_loop")
    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _InlinePredictor)
    clock = iter(np.arange(0, 1000, 0.001))
    monkeypatch.setattr(rollout_loop.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(rollout_loop.time, "sleep", lambda seconds: None)
    env, session = _Env(), _Session()
    parked = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32) if bimanual else None
    rollout_loop.run(env, session, _Mask(), seconds=0.4, instruction="go", shadow=False,
                      camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), lead_steps=4,
                      action_shape=(16, 14 if bimanual else 7), state_padding=parked,
                      timestamp_observations=bimanual, committed_actions=True, stream_observations=stateful,
                      noise_seed=noise_seed)
    assert session.requests[0][:2] == (True, None)
    _, prefix, sensors = session.requests[1]
    assert len(prefix) == 4
    np.testing.assert_array_equal(np.array(env.commands)[12:16], prefix[:, :7])
    np.testing.assert_allclose(np.diff(np.array(env.commands)[:, 0]), 0.01, atol=1e-6)
    if bimanual:
        np.testing.assert_array_equal(prefix[:, 7:], np.tile(parked, (4, 1)))
        assert sensors["timestamp"][0] > 0
    if stateful:
        assert session.observations == list(range(env.frame))
    for _, _, prediction_kwargs in session.requests:
        if noise_seed is None:
            assert "noise_seed" not in prediction_kwargs
        else:
            assert prediction_kwargs["noise_seed"] == noise_seed


def test_rollout_bounds_the_frames_observed_between_predictions(monkeypatch):
    rollout_loop = pytest.importorskip("rollout_loop")
    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _InlinePredictor)
    clock = iter(np.arange(0, 1000, 0.001))
    monkeypatch.setattr(rollout_loop.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(rollout_loop.time, "sleep", lambda seconds: None)

    def longest_observed_run(**limits):
        env, session = _Env(), _Session()
        events, in_predict = [], []
        observe, predict = session.observe, session.predict

        def counted_observe(**kwargs):
            if not in_predict:
                events.append("o")
            observe(**kwargs)

        def counted_predict(**kwargs):
            events.append("p")
            in_predict.append(True)
            try:
                return predict(**kwargs)
            finally:
                in_predict.clear()

        session.observe, session.predict = counted_observe, counted_predict
        rollout_loop.run(env, session, _Mask(), seconds=1.0, instruction="go", shadow=False,
                          camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), lead_steps=4,
                          action_shape=(16, 7), committed_actions=True, stream_observations=True, **limits)
        return max(len(run) for run in "".join(events).split("p"))

    assert longest_observed_run() > 3
    assert longest_observed_run(max_observed_rows=3) == 3


def test_rollout_keeps_at_most_one_streamed_observation_in_flight(monkeypatch):
    """A slow observe round trip must not queue one frame per tick ahead of the next predict."""
    rollout_loop = pytest.importorskip("rollout_loop")
    clock = iter(np.arange(0, 1000, 0.001))
    monkeypatch.setattr(rollout_loop.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(rollout_loop.time, "sleep", lambda seconds: None)
    stalled = []

    class _StalledObserves(_InlinePredictor):
        # Predictions finish inline; observes never return, like a Worker slower than the control tick.
        def submit(self, function, *args, **kwargs):
            if function is rollout_loop.observe:
                stalled.append(Future())
                return stalled[-1]
            return super().submit(function, *args, **kwargs)

    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _StalledObserves)
    rollout_loop.run(_Env(), _Session(), _Mask(), seconds=1.0, instruction="go", shadow=False,
                      camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), lead_steps=4,
                      action_shape=(16, 7), committed_actions=True, stream_observations=True)
    assert len(stalled) == 1


def test_checked_chunk_clips_flux_gripper_overshoot_before_queueing():
    import rollout_loop

    raw = ramp(0)
    raw[:, 6] = np.linspace(0.9199, 1.0504, len(raw))
    session = SimpleNamespace(predict=lambda **kwargs: SimpleNamespace(actions=raw))

    def predict():
        chunk, _ = rollout_loop.checked_chunk(session, {}, np.zeros(7), "go", episode_start=True,
                                               model_label="flux3-action")
        return chunk

    chunk = predict()
    np.testing.assert_array_equal(chunk[:, :6], raw[:, :6])
    np.testing.assert_array_equal(chunk[:, 6], np.minimum(raw[:, 6], 1.0))
    assert raw[-1, 6] > 1.05
    raw[-1, 6] = -0.069
    assert predict()[-1, 6] == 0.0
    raw[-1, 6] = np.nan
    with pytest.raises(ValueError, match="invalid action chunk"):
        predict()


def test_checked_chunk_rejects_changed_committed_rows():
    rollout_loop = pytest.importorskip("rollout_loop")
    session = SimpleNamespace(predict=lambda **kwargs: SimpleNamespace(actions=np.zeros((16, 7))))
    with pytest.raises(ValueError, match="did not preserve the committed action prefix"):
        rollout_loop.checked_chunk(session, {}, np.zeros(7), "go", episode_start=False,
                                    committed_actions=np.ones((1, 7), np.float32))


def test_rollout_replans_if_the_safety_mask_changes_a_committed_command(monkeypatch):
    rollout_loop = pytest.importorskip("rollout_loop")
    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _InlinePredictor)
    clock = iter(np.arange(0, 1000, 0.001))
    monkeypatch.setattr(rollout_loop.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(rollout_loop.time, "sleep", lambda seconds: None)
    env, session = _Env(), _Session()

    class ClipOnce(_Mask):
        def command_target(self, target, measured):
            if len(env.commands) == 12:
                target[0] = measured[0]
            return target

    rollout_loop.run(env, session, ClipOnce(), seconds=0.3, instruction="go", shadow=False,
                      camera_bindings={"top": "front_camera_rgb"}, history_offsets=(),
                      lead_steps=4, committed_actions=True)
    assert session.requests[1][1].shape == (4, 7)
    assert session.requests[2][1] is None


def test_crossfade_ramps_from_last_sent_target_even_when_queue_drained():
    plan = ChunkPlan("crossfade", blend_rows=4)
    plan.add(ramp(0.0, rows=4, step=0.0, gripper=0.1), 0)
    sent = [plan.pop()[1] for _ in range(4)]  # queue is now empty, _sent[-1] holds 0.0
    assert len(plan) == 0
    plan.add(ramp(0.4, rows=8, step=0.0, gripper=0.95), 4)
    after = np.array([row for _, row in drain(plan)])
    # Instead of jumping 0.0 -> 0.4 in one tick, joints ramp [0.08, 0.16, 0.24, 0.32, 0.40, ...] while gripper opens at once.
    np.testing.assert_allclose(after[:5, 0], [0.08, 0.16, 0.24, 0.32, 0.40], atol=1e-5)
    np.testing.assert_allclose(after[:, 6], 0.95, atol=1e-6)
    assert np.abs(np.diff(np.vstack([sent, after])[:, 0])).max() <= 0.08 + 1e-5


def test_rollout_command_substeps_interpolate_arm_joints_and_preserve_immediate_gripper(monkeypatch):
    rollout_loop = pytest.importorskip("rollout_loop")
    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _InlinePredictor)
    now = [0.0]

    def fake_mono():
        now[0] += 0.0005
        return now[0]

    def fake_sleep(sec):
        now[0] += max(0.0, sec)

    monkeypatch.setattr(rollout_loop.time, "monotonic", fake_mono)
    monkeypatch.setattr(rollout_loop.time, "sleep", fake_sleep)

    class GripSession(_Session):
        def predict(self, *, cameras, state, instruction, episode_start, committed_actions=None, **sensors):
            chunk = np.tile(np.asarray(state, dtype=np.float32), (16, 1))
            chunk[:, :6] = (0.04 * (np.arange(16) + 1))[:, None]
            chunk[:, 6] = np.where(np.arange(16) >= 1, 0.9, 0.1)
            return SimpleNamespace(actions=chunk)

    env = _Env()
    rollout_loop.run(env, GripSession(), _Mask(), seconds=0.2, instruction="go", shadow=False,
                      camera_bindings={"top": "front_camera_rgb"}, history_offsets=(),
                      chunk_fusion="crossfade", lead_steps=4, control_hz=15, command_substeps=4)
    cmds = np.array(env.commands)
    # Tick 0 sends 1 command (0.04, grip=0.1); Tick 1 sends 4 substeps [0.05, 0.06, 0.07, 0.08] all with grip=0.9!
    assert len(cmds) >= 5
    np.testing.assert_allclose(cmds[1:5, 0], [0.05, 0.06, 0.07, 0.08], atol=1e-5)
    np.testing.assert_allclose(cmds[1:5, 6], 0.9, atol=1e-6)
