"""The rollout measures where time goes from a worker response to the robot executing its first row."""
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

PREDICT_SECONDS = 0.100
IK_SECONDS = 0.030
FK_SECONDS = 0.002


class _Clock:
    """Simulated time: only the fakes and the loop's sleep move it forward."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds)


class _Session:
    grant = SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)}))

    def __init__(self, clock):
        self.clock = clock
        self.observed = 0

    def observe(self, *, cameras, state, instruction):
        self.observed += 1

    def predict(self, *, state, **_kwargs):
        self.clock.now += PREDICT_SECONDS
        chunk = np.tile(np.asarray(state, dtype=np.float32), (16, 1))
        chunk[:, :6] += 0.01 * np.arange(16)[:, None]
        return SimpleNamespace(actions=chunk)


class _InlinePredictor:
    """Runs each submitted call at once, so a run is deterministic; ``running`` is set during the call."""

    running = False

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, function, *args, **kwargs):
        future = Future()
        _InlinePredictor.running = True
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        finally:
            _InlinePredictor.running = False
        return future

    def shutdown(self, **kwargs):
        pass


class _PoseActions:
    """Stands in for a tool-pose adapter; the identity map, with the cost of FK and IK."""

    def __init__(self, clock, *, unreachable_calls=()):
        self.clock = clock
        self.solved = 0
        self.state_calls = 0
        self.state_calls_on_control_thread = 0
        self.unreachable_calls = set(unreachable_calls)

    def state(self, joints, *, matrix_policy=False):
        self.clock.now += FK_SECONDS
        self.state_calls += 1
        self.state_calls_on_control_thread += not _InlinePredictor.running
        return np.asarray(joints, dtype=np.float32)

    def actions(self, rows, start, *, matrix_policy=False):
        from tool_pose_actions import UnreachableToolPose

        self.clock.now += IK_SECONDS
        self.solved += 1
        if self.solved in self.unreachable_calls:
            raise UnreachableToolPose("test pose out of reach")
        return np.asarray(rows, dtype=np.float32)


class _Env:
    def __init__(self):
        self.position = np.zeros(14, dtype=np.float32)
        self.commands = 0

    def get_obs(self):
        return {"joint_positions": self.position.copy(), "front_camera_rgb": np.zeros((4, 4, 3), np.uint8)}

    def get_robot_state(self):
        return {"joint_positions": self.position.copy()}

    def step_command_only(self, command, wait=False):
        self.position = np.asarray(command, dtype=np.float32).copy()
        self.commands += 1


class _Mask:
    def validate_state(self, state, name):
        return np.asarray(state, dtype=np.float32)

    def command_target(self, target, measured):
        return target


class _Trace:
    def __init__(self):
        self.predictions = []  # PREDICTION_STAGES per chunk, in order
        self.commands = []  # COMMAND_STAGES per accepted chunk, in order
        self.events = []
        self.tick_ms = []

    def prediction(self, *args, **kwargs):
        pass

    def event(self, message, *args):
        self.events.append(message % args if args else message)

    def tick(self, *args, holding, tick_ms=None):
        if tick_ms is not None:
            self.tick_ms.append(tick_ms)

    def latency(self, stages, event=None):
        (self.commands if "response_to_command_ms" in stages else self.predictions).append(stages)
        if event is not None:
            self.events.append(event)


class _SpanRecorder:
    def __init__(self):
        self.spans = []

    def __call__(self, name, start_ns, end_ns, *, attributes=None):
        self.spans.append(SimpleNamespace(name=name, duration_ms=(end_ns - start_ns) / 1e6, attributes=attributes))

    def named(self, name):
        return [span for span in self.spans if span.name == name]


@pytest.fixture
def clock(monkeypatch):
    rollout_loop = pytest.importorskip("rollout_loop")
    clock = _Clock()
    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _InlinePredictor)
    monkeypatch.setattr(rollout_loop.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(rollout_loop.time, "sleep", clock.sleep)
    return clock


@pytest.fixture
def spans(monkeypatch):
    from orchestral.core import tracing

    recorder = _SpanRecorder()
    monkeypatch.setattr(tracing, "record_span", recorder)
    return recorder


def _run(clock, *, session=None, pose=None, env=None, **kwargs):
    import rollout_loop

    trace = _Trace()
    rollout_loop.run(env or _Env(), session or _Session(clock), _Mask(), seconds=3, instruction="go",
                      camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), lead_steps=4,
                      pose_actions=pose or _PoseActions(clock), trace=trace, max_plan_rows=8, model_label="rho",
                      **{"shadow": False, **kwargs})
    return trace


def test_checked_chunk_times_each_stage_and_keeps_ik_out_of_postprocess(clock):
    from rollout_loop import checked_chunk, command_latency, prediction_latency

    timings = {}
    submitted_at = clock.now
    clock.now += 0.004  # behind an earlier observe call on the predictor thread
    _, elapsed = checked_chunk(_Session(clock), {}, np.zeros(7, np.float32), "go", episode_start=True,
                               pose_actions=_PoseActions(clock), timings=timings)
    clock.now += 0.010  # waiting for the control loop
    accepted_at = clock.now
    clock.now += 0.001
    stages = {**prediction_latency(timings, submitted_at),
              **command_latency(timings, observed_at=0.0, accepted_at=accepted_at, commanded_at=clock.now)}
    assert elapsed == pytest.approx(FK_SECONDS + PREDICT_SECONDS + IK_SECONDS)
    assert stages["queue_ms"] == pytest.approx(4)
    assert stages["prepare_ms"] == pytest.approx(1000 * FK_SECONDS)
    assert stages["predict_ms"] == pytest.approx(1000 * PREDICT_SECONDS)
    assert stages["ik_ms"] == pytest.approx(1000 * IK_SECONDS)
    assert stages["postprocess_ms"] == pytest.approx(0)
    assert stages["ready_to_accept_ms"] == pytest.approx(10)
    assert stages["accept_to_command_ms"] == pytest.approx(1)
    assert stages["response_to_command_ms"] == pytest.approx(1000 * IK_SECONDS + 11)
    assert stages["observation_to_command_ms"] == pytest.approx(
        1000 * (FK_SECONDS + PREDICT_SECONDS + IK_SECONDS) + 15)


def test_joint_worker_has_no_ik_stage(clock):
    from rollout_loop import checked_chunk, prediction_latency

    timings = {}
    checked_chunk(_Session(clock), {}, np.zeros(7, np.float32), "go", episode_start=True, timings=timings)
    assert "ik_seconds" not in timings
    assert "ik_ms" not in prediction_latency(timings, submitted_at=0.0)


@pytest.mark.parametrize("mode", ["splice", "crossfade"])
def test_rollout_traces_every_prediction_and_each_first_command(clock, mode, capsys):
    env = _Env()
    trace = _run(clock, env=env, chunk_fusion=mode)
    assert len(trace.commands) >= 3
    assert len(trace.predictions) >= len(trace.commands)
    for stages in trace.predictions:
        assert stages["predict_ms"] == pytest.approx(1000 * PREDICT_SECONDS)
        assert stages["ik_ms"] == pytest.approx(1000 * IK_SECONDS)
    for prediction, command in zip(trace.predictions, trace.commands):
        assert command["response_to_command_ms"] == pytest.approx(
            prediction["ik_ms"] + prediction["postprocess_ms"] + command["ready_to_accept_ms"]
            + command["accept_to_command_ms"])
        assert command["observation_to_command_ms"] + 1e-9 >= (
            prediction["queue_ms"] + prediction["prepare_ms"] + prediction["predict_ms"]
            + command["response_to_command_ms"])
    assert len(trace.tick_ms) == env.commands
    summary = capsys.readouterr().out
    assert f"over {len(trace.predictions)} predictions, {len(trace.commands)} commanded" in summary
    for line in ("queue_ms", "ik_ms", "response_to_command_ms", "tick_to_command_ms",
                 f"outcomes: accepted {len(trace.commands)}"):
        assert line in summary


def test_ik_of_a_dropped_chunk_is_still_measured_and_sent(clock, spans, capsys):
    trace = _run(clock, pose=_PoseActions(clock, unreachable_calls={2}))
    assert "Prediction 2 rejected: unreachable plan" in trace.events
    assert len(trace.predictions) == len(trace.commands) + 1
    assert trace.predictions[1]["ik_ms"] == pytest.approx(1000 * IK_SECONDS)
    dropped = [span for span in spans.named("yam.rollout.ik") if span.attributes["yam.rollout.prediction_id"] == 2]
    assert len(dropped) == 1
    assert dropped[0].attributes["yam.rollout.outcome"] == "unreachable"
    assert dropped[0].duration_ms == pytest.approx(1000 * IK_SECONDS, abs=1e-3)
    assert 2 not in [span.attributes["yam.rollout.prediction_id"]
                     for span in spans.named("yam.rollout.response_to_command")]
    assert "unreachable 1" in capsys.readouterr().out


def test_streamed_observation_kinematics_stay_off_the_control_tick(clock):
    pose, session = _PoseActions(clock), _Session(clock)
    trace = _run(clock, pose=pose, session=session, stream_observations=True)
    assert session.observed > len(trace.predictions)
    assert pose.state_calls >= session.observed + len(trace.predictions)
    assert pose.state_calls_on_control_thread == 0


@pytest.mark.parametrize("shadow", [False, True])
def test_each_prediction_is_a_grafana_span(clock, spans, shadow):
    session = _Session(clock)
    session._trace_attributes = lambda: {"orc.deployment_id": "dep-1", "orc.session_id": "s-1"}
    trace = _run(clock, session=session, shadow=shadow)
    ik, commanded = spans.named("yam.rollout.ik"), spans.named("yam.rollout.response_to_command")
    assert len(ik) == len(trace.predictions) and len(commanded) == len(trace.commands) >= 3
    for span in ik:
        assert span.duration_ms == pytest.approx(1000 * IK_SECONDS, abs=1e-3)
        assert span.attributes["yam.rollout.outcome"] == "accepted"
    for span, command in zip(commanded, trace.commands):
        assert span.duration_ms == pytest.approx(command["response_to_command_ms"], abs=1e-3)
        assert span.attributes["yam.rollout.ik_ms"] == pytest.approx(1000 * IK_SECONDS)
        assert span.attributes["yam.rollout.predict_ms"] == pytest.approx(1000 * PREDICT_SECONDS)
    for span in ik + commanded:
        assert span.attributes["orc.deployment_id"] == "dep-1"
        assert span.attributes["yam.rollout.family"] == "rho"
        assert span.attributes["yam.rollout.shadow"] is shadow
        assert span.attributes["yam.rollout.chunk_fusion"] == "splice"
    assert [span.attributes["yam.rollout.prediction_id"] for span in commanded] == list(
        range(1, len(commanded) + 1))


def test_a_failing_span_never_stops_the_rollout(clock, monkeypatch, capsys):
    from orchestral.core import tracing

    calls = []

    def broken(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("exporter down")

    monkeypatch.setattr(tracing, "record_span", broken)
    trace = _run(clock)
    assert len(trace.commands) >= 3
    assert len(calls) == 1
    assert "Stopped recording latency spans: exporter down" in capsys.readouterr().out


def test_an_sdk_without_span_recording_keeps_the_rerun_trace(clock, monkeypatch, capsys):
    from orchestral.core import tracing

    monkeypatch.delattr(tracing, "record_span")
    trace = _run(clock)
    assert len(trace.commands) >= 3
    assert "cannot record spans" in capsys.readouterr().out


def test_a_short_truncated_plan_finishes_before_replanning_instead_of_missing_prefetch(clock, capsys):
    class TruncatingPoseActions(_PoseActions):
        def actions(self, rows, start, *, matrix_policy=False):
            solved = super().actions(rows, start, matrix_policy=matrix_policy)
            # First two calls return only 1 row (67 ms < 132 ms predict+IK), then full chunks.
            return solved[:1] if self.solved <= 2 else solved

    trace = _run(clock, pose=TruncatingPoseActions(clock))
    out = capsys.readouterr().out
    assert "Tool IK kept 1 of 8 rows." in out
    assert "missed_boundary" not in out
    assert len(trace.commands) >= 4


def test_nonzero_tick_work_keeps_the_configured_30hz_rate(clock):
    class TimedEnv(_Env):
        def __init__(self):
            super().__init__()
            self.command_times = []

        def get_obs(self):
            clock.now += 0.006
            return super().get_obs()

        def step_command_only(self, command, wait=False):
            clock.now += 0.003  # 9 ms total tick_to_command_ms (< 33.3 ms period)
            super().step_command_only(command, wait=wait)
            self.command_times.append(clock.now)

    class ZeroPredictSession(_Session):
        def predict(self, *, state, **_kwargs):
            chunk = np.tile(np.asarray(state, dtype=np.float32), (32, 1))
            chunk[:, :6] += 0.01 * np.arange(32)[:, None]
            return SimpleNamespace(actions=chunk)

    import rollout_loop

    env = TimedEnv()
    pose = _PoseActions(clock)
    pose.clock = SimpleNamespace(now=0.0)  # isolate tick-work pacing from inline predict cost
    rollout_loop.run(env, ZeroPredictSession(clock), _Mask(), seconds=1.0, instruction="go", shadow=False,
                     camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), control_hz=30,
                     action_shape=(32, 7), max_plan_rows=32, lead_steps=18, pose_actions=pose, model_label="declared")
    intervals = np.diff(env.command_times[:20])
    np.testing.assert_allclose(intervals, 1.0 / 30.0, atol=1e-6)


def test_predict_timeout_caps_transport_timeout_and_recovers_within_failure_budget(clock, capsys):
    from rollout_loop import checked_chunk

    transport = SimpleNamespace(_timeout_s=120.0)
    session = _Session(clock)
    session._transport = transport
    checked_chunk(session, {}, np.zeros(7, np.float32), "go", episode_start=True, predict_timeout=5.0)
    assert transport._timeout_s == pytest.approx(5.0)

    class FlakySession(_Session):
        def __init__(self, fail_calls=(2,)):
            super().__init__(clock)
            self.calls = 0
            self.fail_calls = set(fail_calls)

        def predict(self, *, state, **kwargs):
            self.calls += 1
            if self.calls in self.fail_calls:
                clock.now += 0.050
                raise TimeoutError("simulated QUIC timeout")
            return super().predict(state=state, **kwargs)

    # Separated transient blips reset the consecutive counter once a prediction succeeds.
    flaky = FlakySession(fail_calls=(2, 4))
    trace = _run(clock, session=flaky, max_prediction_failures=1, predict_timeout=2.5)
    out = capsys.readouterr().out
    assert "Prediction 2 failed (1/1 allowed): TimeoutError: simulated QUIC timeout. Replanning." in out
    assert "Prediction 4 failed (1/1 allowed): TimeoutError: simulated QUIC timeout. Replanning." in out
    assert "2 recovered failures." in out
    assert len(trace.commands) >= 3

    # Back-to-back failures exceeding the consecutive budget still stop the rollout.
    with pytest.raises(TimeoutError, match="simulated QUIC timeout"):
        _run(clock, session=FlakySession(fail_calls=(2, 3)), max_prediction_failures=1, predict_timeout=2.5)

    with pytest.raises(TimeoutError, match="simulated QUIC timeout"):
        _run(clock, session=FlakySession(fail_calls=(2,)), max_prediction_failures=0, predict_timeout=2.5)


def test_redial_session_transport_reopens_quic_on_same_worker_and_defers_worker_replacement(monkeypatch):
    import threading
    import time
    from orchestral_session_bridge import redial_session_transport
    from orchestral.core import codecs as codecs_mod
    from orchestral.core import transport as transport_mod

    closed_transports = []
    created = []
    prepared = []

    def fake_create_transport(protocol, grant, *, socks5_udp_relay=None, transport_options=None, transaction_records=False):
        t = SimpleNamespace(
            _timeout_s=120.0,
            _closed=False,
            supports_stateful_h264=True,
            supports_connection_grant_cache=True,
            close=lambda: closed_transports.append("new"),
        )
        created.append((protocol, grant.endpoint_host, socks5_udp_relay, t))
        return t

    monkeypatch.setattr(transport_mod, "create_transport", fake_create_transport)
    monkeypatch.setattr(codecs_mod, "close_observation_encoders", lambda cache: cache.clear())

    old_transport = SimpleNamespace(_closed=True, close=lambda: closed_transports.append("old"))
    grant = SimpleNamespace(endpoint_host="100.103.70.121", worker_id="w-1", expires_at=time.time() + 600.0)
    session = SimpleNamespace(
        _closed=False,
        _dead="TimeoutError: timed out",
        _reconnect_required=True,
        _episode_started=True,
        _episode_start_pending=False,
        _predict_lock=threading.Lock(),
        _connection_options={"transport_options": {"congestion_controller": "bbr"}, "transaction_records": False},
        grant=grant,
        protocol="quic",
        _codecs={"images.middle": object()},
        _transport=old_transport,
        _tailnet_node=SimpleNamespace(running=True, socks5_address="127.0.0.1:41887"),
        _negotiate_wire_encoding=lambda: "protobuf",
        _prepare_encoders=lambda: prepared.append(True),
    )

    assert redial_session_transport(session, timeout_s=2.5) is True
    assert created and created[0][:3] == ("quic", "100.103.70.121", "127.0.0.1:41887")
    assert session._transport is created[0][3]
    assert session._transport._timeout_s == pytest.approx(2.5)
    assert session._dead is None and session._reconnect_required is False
    assert session._episode_started is False and session._episode_start_pending is True
    assert session.wire_encoding == "protobuf"
    assert prepared == [True]
    assert closed_transports == ["old"]

    # If the control plane published a new worker_id, defer to Session._reconnect().
    session._dead = "TimeoutError: timed out"
    session._reconnect_required = True
    session._redial_failures = 1
    session._endpoint_client = object()
    session._deployment = SimpleNamespace(
        _connection_grant=lambda _c, refresh=False: SimpleNamespace(
            endpoint_host="100.103.70.222", worker_id="w-2", expires_at=time.time() + 600.0
        )
    )
    assert redial_session_transport(session, timeout_s=2.5) is False
    assert len(created) == 1


def test_non_rtc_crossfade_adapts_prefetch_lead_and_absorbs_late_hold_ticks(monkeypatch, capsys):
    """Regression for hs-f3a: 325-370 ms predict+IK at 30 Hz must not drop prefetches or reset to stale row 0."""
    import rollout_loop

    sim_clock = _Clock()

    class _DelayedFuture:
        def __init__(self, ready_at, value):
            self._ready_at = ready_at
            self._value = value

        def done(self):
            return sim_clock.now >= self._ready_at

        def result(self):
            return self._value

    class _AsyncClockPredictor:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, function, *args, **kwargs):
            t0 = sim_clock.now
            _InlinePredictor.running = True
            try:
                value = function(*args, **kwargs)
            finally:
                _InlinePredictor.running = False
            ready_at = sim_clock.now
            sim_clock.now = t0
            return _DelayedFuture(ready_at, value)

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _AsyncClockPredictor)
    monkeypatch.setattr(rollout_loop.time, "monotonic", sim_clock.monotonic)
    monkeypatch.setattr(rollout_loop.time, "sleep", sim_clock.sleep)

    class _SlowSession:
        grant = SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)}))

        def __init__(self, durations_s):
            self.durations = list(durations_s)
            self.calls = 0

        def predict(self, *, state, **_kwargs):
            idx = min(self.calls, len(self.durations) - 1)
            self.calls += 1
            sim_clock.now += self.durations[idx]
            chunk = np.tile(np.asarray(state, dtype=np.float32), (32, 1))
            chunk[:, :6] += 0.005 * np.arange(32)[:, None]
            return SimpleNamespace(actions=chunk)

    # 1) Steady 330 ms predict + 30 ms IK = 360 ms (> 9 ticks = 300 ms): initial_call_ms adapts lead so
    #    every prefetch lands before queue drain with zero missed_boundary drops and real-time stale row offset.
    trace = _Trace()
    pose = _PoseActions(sim_clock)
    rollout_loop.run(
        _Env(), _SlowSession([0.330]), _Mask(), seconds=3.5, instruction="go", shadow=False,
        camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), control_hz=30,
        action_shape=(32, 7), max_plan_rows=28, lead_steps=9, chunk_fusion="crossfade", fusion_rows=6,
        committed_actions=False, pose_actions=pose, model_label="declared", trace=trace,
        initial_call_ms=360.0,
    )
    out = capsys.readouterr().out
    assert "missed_boundary" not in out
    assert len(trace.commands) >= 5
    # Every prefetched chunk after cold-start skips the ~11 elapsed rows instead of restarting at row 0.
    accepted_events = [ev for ev in trace.events if "accepted starting at row" in ev]
    assert accepted_events[0].endswith("row 0")
    assert all(int(ev.rsplit("row ", 1)[1]) >= 10 for ev in accepted_events[1:])

    # 2) Transient spike causing 2 hold ticks (<= fusion_rows=6) on a prefetched crossfade chunk is absorbed
    #    by advancing pending.slot (+2) instead of dropping the chunk, whereas an 8-tick stall (> 6) replans.
    sim_clock.now = 0.0
    spike_trace = _Trace()
    spike_pose = _PoseActions(sim_clock)
    rollout_loop.run(
        _Env(), _SlowSession([0.150, 0.340, 0.800, 0.150]), _Mask(), seconds=3.5, instruction="go", shadow=False,
        camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), control_hz=30,
        action_shape=(32, 7), max_plan_rows=28, lead_steps=9, chunk_fusion="crossfade", fusion_rows=6,
        committed_actions=False, pose_actions=spike_pose, model_label="declared", trace=spike_trace,
    )
    spike_out = capsys.readouterr().out
    # Prediction 2 (340+32=372 ms vs 300 ms lead -> 2 hold ticks) is accepted at row 9+2=11, not dropped;
    # effective_lead then adapts up to 13, and Prediction 3 (800+32=832 ms -> >6 hold ticks) triggers missed_boundary.
    assert any("Prediction 2 accepted starting at row 1" in ev for ev in spike_trace.events)
    assert any("Prediction 3 dropped after" in ev for ev in spike_trace.events)
    assert "missed_boundary 1" in spike_out


def test_rtc_committed_actions_adapts_prefetch_lead_from_warmup_and_rolling_p95(monkeypatch, capsys):
    """Under committed_actions=True, effective_lead scales up from initial_call_ms / p95(call_ms) to prevent missed_boundary."""
    import rollout_loop

    sim_clock = _Clock()

    class _DelayedFuture:
        def __init__(self, ready_at, value):
            self._ready_at = ready_at
            self._value = value

        def done(self):
            return sim_clock.now >= self._ready_at

        def result(self):
            return self._value

    class _AsyncClockPredictor:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, function, *args, **kwargs):
            t0 = sim_clock.now
            _InlinePredictor.running = True
            try:
                value = function(*args, **kwargs)
            finally:
                _InlinePredictor.running = False
            ready_at = sim_clock.now
            sim_clock.now = t0
            return _DelayedFuture(ready_at, value)

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(rollout_loop, "ThreadPoolExecutor", _AsyncClockPredictor)
    monkeypatch.setattr(rollout_loop.time, "monotonic", sim_clock.monotonic)
    monkeypatch.setattr(rollout_loop.time, "sleep", sim_clock.sleep)

    committed_lengths = []

    class _RtcSlowSession:
        grant = SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)}))

        def predict(self, *, state, committed_actions=None, **_kwargs):
            sim_clock.now += 0.240  # 240 ms > static lead_steps=3 (200 ms at 15 Hz) -> needs adaptive lead >= 5
            chunk = np.tile(np.asarray(state, dtype=np.float32), (16, 1))
            chunk[:, :6] += 0.005 * np.arange(16)[:, None]
            if committed_actions is not None:
                committed_lengths.append(len(committed_actions))
                chunk[: len(committed_actions)] = committed_actions
            return SimpleNamespace(actions=chunk)

    trace = _Trace()
    rollout_loop.run(
        _Env(), _RtcSlowSession(), _Mask(), seconds=3.0, instruction="go", shadow=False,
        camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), control_hz=15,
        action_shape=(16, 7), max_plan_rows=12, lead_steps=3, chunk_fusion="splice",
        committed_actions=True, model_label="dw05", trace=trace,
        initial_call_ms=250.0,
    )
    out = capsys.readouterr().out
    assert "missed_boundary" not in out
    assert committed_lengths and all(k >= 5 for k in committed_lengths)


def test_real_thread_crossfade_and_hold_wake_immediately_on_worker_response():
    """Event-driven wakeup accepts and commands a mid-tick crossfade or held response in < 8 ms (not 66.7 ms)."""
    import time as real_time
    import rollout_loop

    class _RealDelaySession:
        grant = SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (32, 32)}))

        def __init__(self, delay_s):
            self.delay_s = delay_s

        def predict(self, *, state, **_kwargs):
            real_time.sleep(self.delay_s)
            chunk = np.tile(np.asarray(state, dtype=np.float32), (16, 1))
            chunk[:, :6] += 0.01 * (np.arange(16) + 1)[:, None]
            return SimpleNamespace(actions=chunk)

    class _RealEnv(_Env):
        def get_obs(self):
            return {"joint_positions": self.position.copy(), "front_camera_rgb": np.zeros((64, 64, 3), np.uint8)}

    # 1) 15 Hz (66.7 ms period) crossfade with 4 substeps and 22 ms worker RPC (lands mid-tick between substeps):
    #    both ready_to_accept_ms and accept_to_command_ms stay sub-5 ms instead of waiting for the next 15 Hz tick.
    trace = _Trace()
    rollout_loop.run(
        _RealEnv(), _RealDelaySession(0.022), _Mask(), seconds=0.65, instruction="go", shadow=False,
        camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), control_hz=15,
        action_shape=(16, 7), max_plan_rows=8, lead_steps=3, chunk_fusion="crossfade", fusion_rows=3,
        command_substeps=4, model_label="molmoact2", trace=trace,
    )
    assert len(trace.commands) >= 3
    for cmd in trace.commands:
        assert cmd["ready_to_accept_ms"] < 8.0
        assert cmd["accept_to_command_ms"] < 8.0
        assert cmd["response_to_command_ms"] < 10.0
    assert max(trace.tick_ms) < 8.0

    # 2) Held cold-start / splice wakeup (78 ms RPC > 66.7 ms period -> lands 11 ms into tick 1, 55 ms before tick 2):
    #    wakes immediately instead of sleeping out the remaining 55 ms of the held tick.
    hold_trace = _Trace()
    rollout_loop.run(
        _RealEnv(), _RealDelaySession(0.078), _Mask(), seconds=0.60, instruction="go", shadow=False,
        camera_bindings={"top": "front_camera_rgb"}, history_offsets=(), control_hz=15,
        action_shape=(16, 7), max_plan_rows=4, lead_steps=0, chunk_fusion="splice",
        command_substeps=4, model_label="molmoact2", trace=hold_trace,
    )
    assert len(hold_trace.commands) >= 2
    for cmd in hold_trace.commands:
        assert cmd["ready_to_accept_ms"] < 8.0


def test_camera_resizing_runs_on_predictor_thread_when_history_is_stateless(clock, monkeypatch):
    import rollout_loop

    resize_on_control_thread = []
    orig_frames = rollout_loop.frames_for_policy

    def tracked_frames(*args, **kwargs):
        resize_on_control_thread.append(not _InlinePredictor.running)
        return orig_frames(*args, **kwargs)

    monkeypatch.setattr(rollout_loop, "frames_for_policy", tracked_frames)

    class _HiResEnv(_Env):
        def get_obs(self):
            return {"joint_positions": self.position.copy(), "front_camera_rgb": np.zeros((32, 32, 3), np.uint8)}

    trace = _run(clock, env=_HiResEnv(), chunk_fusion="crossfade", stream_observations=True)
    assert len(trace.commands) >= 3
    assert resize_on_control_thread and not any(resize_on_control_thread)


def test_rollout_trace_encodes_and_drains_camera_frames_off_capture_thread(tmp_path):
    import threading
    import time as real_time
    import rerun as rr
    from rollout_loop import record_camera_frame
    from rollout_trace import RolloutTrace

    rrd_path = tmp_path / "cam_trace.rrd"
    recording = rr.RecordingStream("test_cam_trace")
    frame_counts = {"belt": 0}
    lock = threading.Lock()
    t0 = real_time.monotonic()
    with recording:
        recording.save(rrd_path)
        trace = RolloutTrace(recording, t0, SimpleNamespace(encoder="h264"))
        try:
            for i in range(6):
                img = np.full((32, 48, 3), i * 20, dtype=np.uint8)
                record_camera_frame(
                    recording, {"top": "belt"}, frame_counts, lock, t0,
                    "top", img, t0 + 0.01 * i, trace=trace,
                )
        finally:
            trace.stop()
    assert frame_counts["belt"] == 6
    assert rrd_path.stat().st_size > 0
