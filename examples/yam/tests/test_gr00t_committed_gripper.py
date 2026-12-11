"""The GR00T rollout conditions the Worker on a gripper inside the checkpoint range and keeps the executed rows."""

from types import SimpleNamespace

import numpy as np
import pytest

from committed_range import (
    GR00T_COMMITTED_GRIPPER_RANGE,
    gr00t_conditioning_prefix,
    smooth_committed_joint_handoff,
)


def test_open_and_closed_gripper_are_clamped_for_conditioning_only():
    rows = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.02],
                     [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.5]], dtype=np.float32)
    original = rows.copy()
    conditioned = gr00t_conditioning_prefix(rows)
    lo, hi = GR00T_COMMITTED_GRIPPER_RANGE
    assert conditioned[:, 6].tolist() == [float(np.float32(hi)), lo, 0.5]
    assert np.array_equal(conditioned[:, :6], rows[:, :6])
    assert np.array_equal(rows, original)


class _RangeCheckingWorker:
    """Rejects a committed gripper outside the checkpoint's range, as a Worker without the platform clamp does."""

    grant = SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)}))

    def __init__(self):
        self.received = None

    def predict(self, cameras, state, instruction, episode_start, committed_actions=None, **_):
        self.received = committed_actions
        if committed_actions is not None and not (0.0 <= committed_actions[:, 6]).all() \
                or committed_actions is not None and not (committed_actions[:, 6] <= 0.96).all():
            raise PermissionError("Step rejected: GR00T committed actions cannot round-trip through the checkpoint normalization")
        actions = np.tile(np.linspace(0.0, 0.5, 7, dtype=np.float32), (16, 1))
        if committed_actions is not None:
            actions[:len(committed_actions)] = committed_actions
        return SimpleNamespace(actions=actions)


@pytest.mark.parametrize("label", ["GR00T", "gr00t"])
def test_rollout_commits_a_fully_open_gripper_without_the_worker_rejecting_it(label):
    from rollout_loop import checked_chunk

    worker = _RangeCheckingWorker()
    executed = np.tile(np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0], dtype=np.float32), (4, 1))
    chunk, _ = checked_chunk(worker, {}, np.zeros(7, np.float32), "go", episode_start=False,
                             model_label=label, committed_actions=executed)
    assert worker.received[:, 6].max() <= 0.96
    assert np.array_equal(chunk[:4], executed)
    assert chunk[:4, 6].tolist() == [1.0] * 4


def test_probe_clamps_gr00t_committed_gripper_before_querying_worker():
    import managed_rollout

    calls = []

    def predict(**kwargs):
        calls.append(kwargs)
        committed = kwargs.get("committed_actions")
        if committed is not None and not ((0.0 <= committed[:, 6]).all() and (committed[:, 6] <= 0.96).all()):
            raise PermissionError("Step rejected: GR00T committed actions cannot round-trip")
        actions = np.tile(np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.99], dtype=np.float32), (16, 1))
        if committed is not None:
            actions[:len(committed)] = committed
        return SimpleNamespace(actions=actions)

    host = SimpleNamespace(
        identity=dict(state_dim=7, action_dim=7, action_horizon=16, camera_mapping={"top": "top"}, model_ref="gr00t"),
        supports_committed_actions=lambda: True,
        begin_episode=lambda: None,
        session=SimpleNamespace(predict=predict, grant=SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)}))),
    )
    managed_rollout.probe(host, "gr00t", "go", committed_actions=True)
    assert len(calls) == 2
    assert calls[1]["committed_actions"][0, 6] == pytest.approx(0.95)


def test_smooth_committed_joint_handoff_ramps_replacement_seam_and_preserves_gripper():
    prefix = np.array([
        [0.00, 1.00, 1.00, -0.50, 0.00, 0.00, 0.00],
        [0.00, 1.02, 1.02, -0.50, 0.00, 0.00, 0.00],
        [0.00, 1.04, 1.04, -0.50, 0.00, 0.00, 0.00],
    ], dtype=np.float32)
    # Stock replacement suffix: internally smooth (0.02 rad/tick), but starts 0.48 rad away from prefix[-1]
    # and opens the gripper immediately at row 3 over the red case.
    suffix = np.stack([
        np.array([0.00, 1.52 + 0.02 * i, 1.52 + 0.02 * i, -0.50, 0.00, 0.00, 0.96 if i < 5 else 0.0], dtype=np.float32)
        for i in range(9)
    ])
    raw = np.concatenate([prefix, suffix], axis=0)
    smoothed = smooth_committed_joint_handoff(raw, prefix_len=3, ramp_rows=4)

    # Committed prefix and all gripper targets are preserved bit-for-bit.
    np.testing.assert_array_equal(smoothed[:3], prefix)
    np.testing.assert_array_equal(smoothed[:, 6], raw[:, 6])
    # Single-tick 0.48 rad seam jump is reduced by >3x, and trajectory rejoins raw exactly by prefix_len + ramp_rows.
    assert np.max(np.abs(np.diff(smoothed[:, :6], axis=0))) < 0.14
    np.testing.assert_allclose(smoothed[7:, :6], raw[7:, :6], atol=1e-6)


def test_other_models_still_send_the_rows_exactly_as_committed():
    from rollout_loop import checked_chunk

    worker = _RangeCheckingWorker()
    committed = np.tile(np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.5], dtype=np.float32), (2, 1))
    checked_chunk(worker, {}, np.zeros(7, np.float32), "go", episode_start=False, model_label="Rho",
                  committed_actions=committed)
    assert np.array_equal(worker.received, committed)


@pytest.mark.parametrize("family", ["gr00t", "molmoact2"])
def test_lead_2_plan_8_isolates_next_committed_prefix_from_seam_ramp_and_chops_stale_tail_close(family):
    from rollout_loop import checked_chunk

    # Simulate a 16-row chunk with a 2-row committed prefix, a 0.30 rad C0 seam step at row 2,
    # open gripper across rows 0..7, and a premature 600-733 ms dead-reckoned close in rows 8..11.
    prefix = np.array([
        [0.00, 2.20, 1.40, -0.30, -0.60, -1.00, 0.95],
        [0.00, 2.22, 1.42, -0.30, -0.60, -1.00, 0.95],
    ], dtype=np.float32)
    raw = np.tile(np.array([0.00, 2.52, 1.42, -0.30, -0.60, -1.00, 0.95], dtype=np.float32), (16, 1))
    raw[:2] = prefix
    raw[8:12, 6] = [0.48, 0.13, 0.05, 0.01]  # premature tail close in rows 8..11

    session = SimpleNamespace(
        predict=lambda **_kw: SimpleNamespace(actions=raw.copy()),
        grant=SimpleNamespace(io_spec=SimpleNamespace(cameras={"top": (4, 4)})),
    )
    chunk, _ = checked_chunk(
        session, {}, prefix[0], "go", episode_start=False,
        action_shape=(16, 7), model_label=family, max_plan_rows=8, committed_actions=prefix,
    )
    assert chunk.shape == (8, 7)
    # Premature tail close in rows 8..11 is completely dropped:
    assert np.all(chunk[:, 6] >= 0.95)
    # Seam ramp finishes over rows 2..5, leaving rows 6..7 (next 2-row committed prefix) exact:
    np.testing.assert_allclose(chunk[6:8, :6], raw[6:8, :6], atol=1e-6)
