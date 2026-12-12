"""Orchestral prediction sessions and the local stdio bridge for YAM.

The SDK is imported lazily so the robot can use a separate Python 3.12 runtime.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# BimanualYAM contract facts (single source of truth for both processes)
# ---------------------------------------------------------------------------

#: Physical camera roles on the YAM rig. The selected client adapter maps these
#: roles to the deployment's advertised input names.
CAMERA_KEYS: Tuple[str, str, str] = ("top", "left", "right")
STATE_DIM = 14
ACTION_HORIZON = 30
ACTION_SPACE = "joint_position"
TOOL_POSE_ADAPTER = "tool_pose_rot6d"
TOOL_POSE_MATRIX_ADAPTER = "tool_pose_matrix"
#: Values converted from the deployment's declared semantics (declared_tool_poses.py): the contract's shapes
#: are taken as declared; cameras map by their names, as for any model, unless the rig gives a camera map.
DECLARED_ADAPTER = "declared_semantics"
#: Rho: absolute end-effector rows [x y z qx qy qz qw gripper] (xyzw quaternion, gripper 1 = open).
TOOL_POSE_QUAT_ADAPTER = "tool_pose_quat"
#: One YAM arm in a 14-value two-arm layout (left arm in 0..6, right arm parked by the rollout).
SINGLE_ARM_IN_14 = "single_arm_in_14"
PRAXIS_HOLESAW_BIMANUAL = "praxis_holesaw_bimanual"
TEMPORAL_JOINT_ADAPTER = "temporal_joint"
GR00T_YAM_ADAPTER = "gr00t_yam"
from committed_range import gr00t_conditioning_prefix  # noqa: E402
NOISE_SCHEME = "numpy-pcg64-15x32-fp32-v1"


def parse_noise_seed(value: str) -> int:
    seed = int(value)
    if not 0 <= seed < 2**64:
        raise ValueError("noise seed must be an unsigned 64-bit integer")
    return seed


#: Environment variable naming a Python >= 3.12 interpreter that can import the
#: official ``orchestral`` package, used when the robot runtime cannot.
ORCHESTRAL_PYTHON_ENV = "ORCHESTRAL_PYTHON"
_QUIC_SNAPSHOT_ENV = "ORC_QUIC_STATS_SNAPSHOT"


@contextmanager
def _quic_snapshots():
    """Enable the SDK's native connection diagnostics for this session."""
    original = os.environ.get(_QUIC_SNAPSHOT_ENV)
    os.environ.setdefault(_QUIC_SNAPSHOT_ENV, "1")
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(_QUIC_SNAPSHOT_ENV, None)


def redial_session_transport(session: Any, *, timeout_s: Optional[float] = None) -> bool:
    """Re-open a Session's QUIC transport onto the same live Worker after a transport timeout.

    When ``QuicTransport.request`` times out it closes itself and marks ``session._dead``. The SDK's
    own ``Session._reconnect`` requires a newly published replacement ``worker_id``
    (``validate_successor``), so against the same still-healthy Worker every subsequent ``predict``
    would otherwise fail with ``ConnectionError('No replacement worker has been published...')``.
    Re-dialing ``create_transport`` over the already-joined ``_tailnet_node`` recovers in ~150 ms.
    """
    if session is None or getattr(session, "_closed", False):
        return False
    dead = getattr(session, "_dead", None)
    transport = getattr(session, "_transport", None)
    if dead is None and getattr(transport, "_closed", False) is not True:
        return False
    required = ("_predict_lock", "_connection_options", "grant", "protocol", "_codecs",
                "_negotiate_wire_encoding", "_prepare_encoders")
    if not all(hasattr(session, attr) for attr in required):
        return False

    from dataclasses import replace
    from orchestral.core import codecs as _codecs
    from orchestral.core import transport as _transport_mod

    with session._predict_lock:
        if getattr(session, "_closed", False):
            return False
        dead = getattr(session, "_dead", None)
        transport = getattr(session, "_transport", None)
        if dead is None and getattr(transport, "_closed", False) is not True:
            return False
        grant = session.grant
        prior_failures = int(getattr(session, "_redial_failures", 0))
        deployment = getattr(session, "_deployment", None)
        endpoint_client = getattr(session, "_endpoint_client", None)
        expires_at = getattr(grant, "expires_at", float("inf"))
        if (
            deployment is not None
            and endpoint_client is not None
            and (prior_failures > 0 or time.time() >= expires_at - 30.0)
        ):
            refreshed = deployment._connection_grant(endpoint_client, refresh=True)
            if getattr(refreshed, "worker_id", "") != getattr(grant, "worker_id", ""):
                # A replacement Worker was published; let Session._reconnect() validate and switch to it.
                return False
            grant = replace(refreshed, endpoint_host=grant.endpoint_host)

        node = getattr(session, "_tailnet_node", None)
        socks5_udp_relay = (
            node.socks5_address if node is not None and getattr(node, "running", False)
            else os.environ.get(_transport_mod.SOCKS5_UDP_RELAY_ENV) or None
        )
        _codecs.close_observation_encoders(session._codecs)
        if callable(getattr(transport, "close", None)):
            transport.close()
        options = getattr(session, "_connection_options", {}) or {}
        connect_timeout = max(8.0, float(timeout_s)) if timeout_s is not None else None
        orig_op_timeout = getattr(_transport_mod, "_quic_operation_timeout_seconds", None)
        new_transport = None
        try:
            if connect_timeout is not None and callable(orig_op_timeout):
                _transport_mod._quic_operation_timeout_seconds = lambda _accel: connect_timeout
            try:
                with _quic_snapshots():
                    new_transport = _transport_mod.create_transport(
                        session.protocol,
                        grant,
                        socks5_udp_relay=socks5_udp_relay,
                        transport_options=options.get("transport_options"),
                        transaction_records=bool(options.get("transaction_records", False)),
                    )
            finally:
                if connect_timeout is not None and callable(orig_op_timeout):
                    _transport_mod._quic_operation_timeout_seconds = orig_op_timeout
            if timeout_s is not None and isinstance(getattr(new_transport, "_timeout_s", None), (int, float)):
                new_transport._timeout_s = min(float(new_transport._timeout_s), float(timeout_s))
            session.grant = grant
            session._transport = new_transport
            session._supports_stateful_h264 = bool(getattr(new_transport, "supports_stateful_h264", False))
            session._supports_connection_grant_cache = bool(
                getattr(new_transport, "supports_connection_grant_cache", False)
            )
            if getattr(session, "_offload_recorder", None) is not None and hasattr(new_transport, "request_progress"):
                new_transport.request_progress = session._offload_progress
            session.wire_encoding = session._negotiate_wire_encoding()
            session._observe_capability = None
            session._prepare_encoders()
        except BaseException:
            session._redial_failures = prior_failures + 1
            if new_transport is not None and callable(getattr(new_transport, "close", None)):
                new_transport.close()
            session._dead = dead or "transport redial failed"
            session._reconnect_required = True
            raise
        session._redial_failures = 0
        session._dead = None
        session._reconnect_required = False
        session._episode_started = False
        session._episode_start_pending = True
        return True

#: SDK image encoders supported for both managed and direct sessions.
OBSERVATION_ENCODINGS: Tuple[str, ...] = ("jpeg", "h264")

#: Raw bridge frames are always contiguous ``HxWx3`` ``uint8``: the one shape
#: every camera in this rig produces and the only one the SDK's capture path
#: takes without a conversion of its own.
RAW_FRAME_DTYPE = "uint8"

_FRAME_MAGIC = b"SVYB"
_FRAME_PREFIX = struct.Struct("<4sII")
_MAX_BUFFERS = 16


class OrchestralBridgeError(RuntimeError):
    """An Orchestral session/bridge failure with an optional remote error type."""

    def __init__(self, message: str, *, error_type: Optional[str] = None):
        super().__init__(message)
        self.error_type = error_type


# ---------------------------------------------------------------------------
# Local parent/child framing
# ---------------------------------------------------------------------------


def frame_parts(header: Mapping[str, Any], buffers: Sequence[bytes] = ()) -> List[Any]:
    """The pieces of one frame in wire order, ready to be written in sequence.

    Returned as pieces rather than one joined blob because the raw-pixel wire
    moves ~2 MB per act (three 360x640x3 frames). Joining first would copy
    every one of those bytes an extra time, on the act hot path, to produce a
    buffer the pipe then copies again -- so the caller writes the pieces and
    the pixels are read straight out of the capture buffer.
    """
    if len(buffers) > _MAX_BUFFERS:
        raise ValueError(f"a bridge frame carries at most {_MAX_BUFFERS} buffers")
    for buffer in buffers:
        # memoryview is a first-class payload here: the raw-pixel wire hands
        # over a zero-copy view of the capture buffer rather than a copy of it.
        if not isinstance(buffer, (bytes, bytearray, memoryview)) or not len(buffer):
            raise ValueError("bridge frame buffers must be non-empty bytes")
        if len(buffer) > 0xFFFFFFFF:
            raise ValueError("bridge frame buffer exceeds uint32 framing")
    encoded_header = json.dumps(
        dict(header),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded_header) > 0xFFFFFFFF:
        raise ValueError("bridge frame header exceeds uint32 framing")
    lengths = struct.pack(f"<{len(buffers)}I", *(len(buffer) for buffer in buffers))
    return [
        _FRAME_PREFIX.pack(_FRAME_MAGIC, len(encoded_header), len(buffers)),
        lengths,
        encoded_header,
        *buffers,
    ]


def encode_frame(header: Mapping[str, Any], buffers: Sequence[bytes] = ()) -> bytes:
    """Encode one ``(JSON header, raw buffers)`` frame as a single blob."""
    return b"".join(bytes(part) for part in frame_parts(header, buffers))


def raw_frame_spec(buffer_index: int, height: int, width: int) -> Dict[str, Any]:
    """Describe one raw camera buffer in an ``act`` header."""
    return {
        "buffer": int(buffer_index),
        "height": int(height),
        "width": int(width),
        "dtype": RAW_FRAME_DTYPE,
    }


def raw_frame_array(data: bytes, spec: Mapping[str, Any]) -> Any:
    """Rebuild one ``HxWx3`` ``uint8`` frame from a bridge buffer, without a copy.

    ``numpy`` is imported lazily: this module must stay importable on the
    robot runtime with nothing but the standard library at module level.
    """
    import numpy as np

    dtype = str(spec.get("dtype", RAW_FRAME_DTYPE))
    if dtype != RAW_FRAME_DTYPE:
        raise OrchestralBridgeError(
            f"raw bridge frames must be {RAW_FRAME_DTYPE}, got {dtype!r}"
        )
    try:
        height = int(spec["height"])
        width = int(spec["width"])
    except (KeyError, TypeError, ValueError) as exc:
        raise OrchestralBridgeError("raw bridge frame is missing its height/width") from exc
    expected = height * width * 3
    if len(data) != expected:
        # A truncated or mis-shaped buffer must never be silently reinterpreted:
        # a reshape that happens to fit would hand the model a sheared image and
        # nothing downstream could tell.
        raise OrchestralBridgeError(
            f"raw bridge frame carries {len(data)} bytes, expected {expected} "
            f"for {height}x{width}x3 {RAW_FRAME_DTYPE}"
        )
    return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)


def _frame_is_empty(value: Any) -> bool:
    """True for a camera slot carrying no pixels -- bytes or array alike."""
    if value is None:
        return True
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value) == 0
    size = getattr(value, "size", None)
    if size is not None:
        return int(size) == 0
    return not value


def missing_cameras(images: Mapping[str, Any], camera_keys=CAMERA_KEYS) -> List[str]:
    """Camera keys with no usable frame, for either payload shape.

    A plain ``not images.get(key)`` cannot do this job any more: a numpy array
    has no truth value, so the check that exists to *report* a stalled camera
    would itself raise instead.
    """
    return [key for key in camera_keys if _frame_is_empty(images.get(key))]


def _observation_frame(value: Any) -> Any:
    """Hand the SDK what it must own.

    Pre-encoded bytes ride the stateless JPEG wire verbatim. Raw pixels are
    passed through untouched so ``capture_observation`` fits them and the
    session's own encoder mints the payload -- the only order in which a
    stateful wire is safe.
    """
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return value


def _pixels(value: Any) -> Any:
    """``HxWx3`` ``uint8`` array; ``Session.predict`` takes arrays, not jpeg bytes."""
    import io

    import numpy as np
    from PIL import Image

    if isinstance(value, (bytes, bytearray, memoryview)):
        return np.asarray(Image.open(io.BytesIO(value)).convert("RGB"))
    return np.asarray(value, dtype=np.uint8)


#: Exact image names per adapter whose views carry no role words: the checkpoint's own numbering or
#: its original rig's names. Only a set of these names that includes the overhead view is accepted.
_ADAPTER_VIEW_NAMES = {
    TOOL_POSE_QUAT_ADAPTER: {"0": "top", "1": "left", "2": "right"},
    SINGLE_ARM_IN_14: {"cam_high": "top", "cam_left_wrist": "left", "cam_right_wrist": "right"},
}


def _camera_role(name: str, policy_adapter: str = "identity") -> Optional[str]:
    """Resolve a named view to this rig's physical camera, never by input order."""
    terminal = re.split(r"[./]", name)[-1].lower()
    if policy_adapter == GR00T_YAM_ADAPTER:
        # The GR00T export calls the overhead view "top_left"; the older YAM export calls it "belt".
        known = {"top_left": "top", "belt": "top", "wrist": "left"}
        if terminal in known:
            return known[terminal]
    tokens = set(re.split(r"[_\-]+", terminal))
    # Camera names carry namespaces, view labels, stream numbers and encodings.
    # Only interpret known view vocabulary: e.g. exterior_image_0_left is not
    # evidence that an external camera is mounted on the left wrist.
    neutral = {"cam", "camera", "image", "images", "rgb", "view", "wrist"}
    labels = {"top", "middle", "overhead", "base", "left", "right"}
    if any(token not in neutral | labels and not token.isdigit() for token in tokens):
        return None
    roles = set()
    if tokens & {"top", "middle", "overhead", "base"}:
        roles.add("top")
    roles.update(tokens & {"left", "right"})
    # An unspecified wrist and conflicting view labels must never be guessed.
    if len(roles) != 1 or ("top" in roles and "wrist" in tokens):
        return None
    return roles.pop()


def _checkpoint_input_names(
    contract: Any, policy_adapter="identity", *, allow_camera_subset=False,
) -> Tuple[Dict[str, str], str]:
    """Map ``CAMERA_KEYS`` and the state vector onto the contract's input names.

    Cameras match an image input whose name ends in ``.<key>`` (or is ``<key>``).
    The physical overhead camera is called ``top`` locally and ``middle`` by
    native pi0.5 contracts; both names refer to that same camera.
    the state matches the single state input. Anything this embodiment cannot
    fill, or leaves unfilled, is refused here rather than by the SDK's
    validator, whose message would not say which side is wrong.
    """
    features = list(contract.inputs or ())
    if not features or any(f.name is None for f in features):
        raise OrchestralBridgeError(
            f"checkpoint input contract is not fully named (resolution={contract.resolution!r})"
        )
    images = [f.name for f in features if f.modality == "image"]
    state_features = [f for f in features if f.modality == "state"]
    states = [f.name for f in state_features]
    single_arm = len(state_features) == 1 and tuple(getattr(state_features[0], "shape", ()) or ()) == (7,)
    if policy_adapter == "pi05_yam_red_cap":
        available_cameras = {
            "top": "base_0_rgb",
            "left": "left_wrist_0_rgb",
            "right": "right_wrist_0_rgb",
        }
        cameras = {
            role: name for role, name in available_cameras.items()
            if name in images
        }
        if (
            not cameras
            or set(images) != set(cameras.values())
            or states != ["state"]
        ):
            raise OrchestralBridgeError(
                "pi05_yam_red_cap requires one or more recognized OpenPI camera slots "
                "(base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb) plus state; "
                f"got image inputs {images} and state inputs {states}. "
                "Import with policy_config=none to preserve checkpoint input names."
            )
        return cameras, "state"
    if policy_adapter == TOOL_POSE_MATRIX_ADAPTER and set(images) == {"exterior", "wrist"} and len(states) == 1:
        return {"top": "exterior", "left": "wrist"}, states[0]
    if policy_adapter == PRAXIS_HOLESAW_BIMANUAL:
        if set(images) != {"top_left", "wrist_left", "wrist_right"} or len(states) != 1:
            raise OrchestralBridgeError("Bimanual Holesaw requires the overhead and both Praxis wrist slots")
        return {"top": "top_left", "left": "wrist_right", "right": "wrist_left"}, states[0]
    views = _ADAPTER_VIEW_NAMES.get(policy_adapter)
    if views is not None:
        terminals = {re.split(r"[./]", name)[-1].lower(): name for name in images}
        if (len(terminals) == len(images) and set(terminals) <= set(views)
                and any(views[t] == "top" for t in terminals) and len(states) == 1):
            return {views[t]: name for t, name in terminals.items()}, states[0]
        raise OrchestralBridgeError(
            f"{policy_adapter} requires image inputs named from {sorted(views)} including the overhead "
            f"view; got {images}")
    # This rig's GR00T hole-saw layout: ``top_left`` is the overhead (middle)
    # camera, confirmed by the operator. Only this exact trio is accepted, so
    # ``top_left`` beside any other set of views is still refused as ambiguous.
    terminals = {re.split(r"[./]", name)[-1].lower(): name for name in images}
    # The same names on a single-arm export with one wrist view are accepted too.
    wrists = {"left": "wrist_left", "right": "wrist_right"}
    if (len(terminals) == len(images) and len(states) == 1 and "top_left" in terminals
            and set(terminals) - {"top_left"} and set(terminals) <= {"top_left", *wrists.values()}
            and (len(images) == 3 or single_arm)):
        # A single-arm export may carry the overhead view and one wrist only.
        return {"top": terminals["top_left"],
                **{role: terminals[name] for role, name in wrists.items() if name in terminals}}, states[0]
    cameras: Dict[str, str] = {}
    for key in CAMERA_KEYS:
        matches = [name for name in images if _camera_role(name, policy_adapter) == key]
        if not matches and (allow_camera_subset or single_arm and key in ("left", "right")):
            continue
        if len(matches) != 1:
            raise OrchestralBridgeError(
                f"checkpoint input contract has {len(matches)} image inputs for camera "
                f"{key!r} (image inputs: {images}); expected an unambiguous "
                "overhead/base view and left/right wrist views"
            )
        cameras[key] = matches[0]
    unused = sorted(set(images) - set(cameras.values()))
    if not cameras or unused or len(states) != 1:
        raise OrchestralBridgeError(
            f"checkpoint input contract does not match cameras {list(CAMERA_KEYS)} plus "
            f"one state vector: unmatched image inputs {unused}, state inputs {states}"
        )
    return cameras, states[0]


def _checkpoint_geometry(contract: Any, policy_adapter="identity", *, allow_camera_subset=False) -> Dict[str, Any]:
    """Read physical dimensions and camera geometry from the deployed contract."""
    camera_names, state_name = _checkpoint_input_names(
        contract, policy_adapter, allow_camera_subset=allow_camera_subset,
    )
    features = {feature.name: feature for feature in contract.inputs}
    result: Dict[str, Any] = {"camera_inputs": {}, "camera_mapping": camera_names}
    state_shape = getattr(features[state_name], "shape", None)
    outputs = _jsonable(getattr(contract, "outputs", None) or {})
    action_shape = (outputs.get("actions") or {}).get("shape")
    if state_shape is not None or action_shape is not None:
        pairs = {
            TOOL_POSE_ADAPTER: {(7, 10)},
            TOOL_POSE_MATRIX_ADAPTER: {(8, 13), (16, 26)},
            PRAXIS_HOLESAW_BIMANUAL: {(16, 26)},
            TOOL_POSE_QUAT_ADAPTER: {(8, 8)},
            SINGLE_ARM_IN_14: {(14, 14)},
        }.get(policy_adapter, {(7, 7), (14, 14)})
        if (not state_shape or len(state_shape) != 1
                or not action_shape or len(action_shape) != 2
                or (state_shape[0], action_shape[1]) not in pairs
                or not isinstance(action_shape[0], int) or action_shape[0] <= 0):
            raise OrchestralBridgeError(
                f"unsupported checkpoint state/action shapes: {state_shape}, {action_shape}"
            )
        result.update(state_dim=state_shape[0], action_dim=action_shape[1],
                      action_horizon=action_shape[0])
    for key, name in camera_names.items():
        feature = features[name]
        shape = getattr(feature, "shape", None)
        if shape is None:
            continue
        layout = getattr(feature, "layout", None) or "HWC"
        if len(shape) != 3 or layout not in ("HWC", "CHW"):
            raise OrchestralBridgeError(f"unsupported checkpoint image shape/layout for {name}: {shape}/{layout}")
        height, width, channels = shape if layout == "HWC" else (shape[1], shape[2], shape[0])
        if channels != 3 or getattr(feature, "dtype", "uint8") not in (None, "uint8"):
            raise OrchestralBridgeError(f"checkpoint image {name} must accept uint8 RGB")
        result["camera_inputs"][key] = dict(height=height, width=width, layout=layout)
    return result


def _checkpoint_pixels(value: Any, geometry: Mapping[str, Any]) -> Any:
    """Fit raw RGB pixels to the checkpoint tensor; H.264 encoding stays in Orchestral."""
    import cv2
    import numpy as np

    pixels = _pixels(value)
    height, width = geometry.get("height"), geometry.get("width")
    if height and width and pixels.shape[:2] != (height, width):
        source_h, source_w = pixels.shape[:2]
        ratio = max(source_w / width, source_h / height)
        nw, nh = max(1, int(source_w / ratio)), max(1, int(source_h / ratio))
        resized = cv2.resize(pixels, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if (nh, nw) == (height, width):
            pixels = resized
        else:
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            y0 = (height - nh) // 2
            x0 = (width - nw) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = resized
            pixels = canvas
    if geometry.get("layout") == "CHW":
        pixels = pixels.transpose(2, 0, 1)
    return np.ascontiguousarray(pixels)


def _read_exactly(stream: Any, size: int) -> bytes:
    """Read exactly ``size`` bytes or raise; pipes may return short reads."""
    chunks: List[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("Orchestral bridge stream closed mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream: Any) -> Tuple[Dict[str, Any], List[bytes]]:
    """Read one frame written by :func:`encode_frame`. Raises ``EOFError`` at end."""
    prefix = stream.read(_FRAME_PREFIX.size)
    if not prefix:
        raise EOFError("Orchestral bridge stream closed")
    if len(prefix) < _FRAME_PREFIX.size:
        prefix += _read_exactly(stream, _FRAME_PREFIX.size - len(prefix))
    magic, header_len, buffer_count = _FRAME_PREFIX.unpack(prefix)
    if magic != _FRAME_MAGIC:
        raise ValueError("Orchestral bridge frame magic does not match")
    if buffer_count > _MAX_BUFFERS:
        raise ValueError("Orchestral bridge frame declares too many buffers")
    lengths = (
        struct.unpack(f"<{buffer_count}I", _read_exactly(stream, 4 * buffer_count))
        if buffer_count
        else ()
    )
    header = json.loads(_read_exactly(stream, header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Orchestral bridge frame header must be a JSON object")
    return header, [_read_exactly(stream, length) for length in lengths]


def write_frame(stream: Any, header: Mapping[str, Any], buffers: Sequence[bytes] = ()) -> None:
    for part in frame_parts(header, buffers):
        stream.write(part)
    stream.flush()


# ---------------------------------------------------------------------------
# The official-SDK half
# ---------------------------------------------------------------------------


@contextmanager
def _startup_step(description: str):
    """Report slow SDK startup steps on stderr, leaving stdout for IPC."""
    started = time.monotonic()
    done = threading.Event()

    def report_wait():
        while not done.wait(10):
            print(
                f"[orchestral bridge] Still {description} "
                f"({time.monotonic() - started:.0f}s)",
                file=sys.stderr,
                flush=True,
            )

    def report(message: str):
        print(f"[orchestral bridge] {message}", file=sys.stderr, flush=True)

    report(f"Starting: {description}")
    monitor = threading.Thread(target=report_wait, daemon=True)
    monitor.start()
    try:
        yield
    except Exception:
        report(f"Failed while {description} ({time.monotonic() - started:.1f}s)")
        raise
    else:
        report(f"Done: {description} ({time.monotonic() - started:.1f}s)")
    finally:
        done.set()
        monitor.join()


def _session_codec_kwargs(factory: Any, encoder: str) -> Dict[str, Any]:
    """Low-latency H.264 encoder options when the SDK factory supports ``codec_options``."""
    if encoder != "h264":
        return {}
    try:
        import inspect

        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return {}
    if "codec_options" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {"codec_options": {"video": {"preset": "ultrafast", "threads": 4}}}
    return {}


class OrchestralSessionHost:
    """One Orchestral prediction session for the entire evaluation."""

    def __init__(self, *, deployment_id: str, instruction=None, observation_encoding="h264",
                 policy_adapter="identity", allow_camera_subset=False, camera_map=None):
        if not deployment_id:
            raise OrchestralBridgeError("a managed Orchestral deployment id is required")
        if observation_encoding not in OBSERVATION_ENCODINGS:
            raise OrchestralBridgeError(f"unsupported observation encoding: {observation_encoding!r}")
        if policy_adapter not in {"identity", "pi05_yam_red_cap", TOOL_POSE_ADAPTER, TOOL_POSE_MATRIX_ADAPTER,
                                   TEMPORAL_JOINT_ADAPTER, GR00T_YAM_ADAPTER, PRAXIS_HOLESAW_BIMANUAL,
                                   TOOL_POSE_QUAT_ADAPTER, SINGLE_ARM_IN_14, DECLARED_ADAPTER}:
            raise OrchestralBridgeError(f"unsupported policy_adapter: {policy_adapter!r}")
        if camera_map and policy_adapter != DECLARED_ADAPTER:
            raise OrchestralBridgeError("only a declared-semantics deployment takes a camera map")
        self.policy_adapter = policy_adapter
        self.allow_camera_subset = allow_camera_subset
        #: Rig camera role ("top", "left", "right") for each image input name of the deployment.
        self.camera_map = dict(camera_map or {})
        self.deployment_id = deployment_id
        self.instruction = instruction
        self.observation_encoding = observation_encoding
        self._client = self._session = None
        self._episode_start = True
        self.identity = {}
        self._route_samples = deque(maxlen=256)
        self._route_stop = threading.Event()
        self._route_thread = None

    def _start_route_sampling(self, session):
        status = getattr(getattr(session, "_tailnet_node", None), "status", None)
        if not callable(status):
            return
        try:
            from orchestral.core.tailnet import summarize_tailscale_peer_state
        except ImportError:
            return

        def sample():
            while not self._route_stop.is_set():
                started = time.time_ns()
                try:
                    peer = summarize_tailscale_peer_state(status(), session.grant.endpoint_host)
                except Exception:
                    peer = {"found": False}
                self._route_samples.append({**peer, "sample_started_unix_ns": started,
                                            "recorded_unix_ns": time.time_ns()})
                self._route_stop.wait(0.25)

        self._route_samples.clear()
        self._route_stop.clear()
        self._route_thread = threading.Thread(target=sample, name="yam-tailnet-path", daemon=True)
        self._route_thread.start()

    def _prediction_transport(self, started_ns, completed_ns, elapsed_us):
        session = self._session
        transport = getattr(session, "_transport", None)
        diagnostics = {
            "started_unix_ns": started_ns,
            "completed_unix_ns": completed_ns,
            "sdk_predict_us": elapsed_us,
            "client_ipc_us": dict(getattr(transport, "last_request_stage_timings_us", {})),
            "client_quic": dict(getattr(session, "last_transport_stats", {})),
        }
        samples = self._route_samples.copy()
        before = [sample for sample in samples if sample["recorded_unix_ns"] < started_ns]
        during = [sample for sample in samples if started_ns <= sample["recorded_unix_ns"] <= completed_ns]
        diagnostics["tailscale_samples"] = before[-1:] + during
        if elapsed_us >= 300_000:
            reader = getattr(transport, "read_last_native_quic_transaction", None)
            native = reader() if callable(reader) else {}
            timestamp = native.get("recorded_unix_ns")
            if isinstance(timestamp, int) and started_ns <= timestamp <= time.time_ns():
                diagnostics["client_transaction"] = {
                    key: native[key] for key in (
                        "recorded_unix_ns", "stream_id", "request_bytes", "response_bytes",
                        "timings_us", "stats_delta",
                    ) if key in native
                }
        return diagnostics

    def _configure(self, spec):
        from types import SimpleNamespace
        history = getattr(spec, "camera_history", {}) or {}
        if self.policy_adapter == TEMPORAL_JOINT_ADAPTER and history:
            mapping = {"top": "images.scene", "left": "images.wrist"}
            names = set(mapping.values())
            rows = len(history.get("images.scene", ()))
            offsets = tuple(range(1 - rows, 1))
            modalities = getattr(spec, "modalities", {})
            horizon, width = spec.action_shape
            if (set(spec.cameras) != names or set(history) != names or rows <= 1
                    or any(tuple(history[name]) != offsets for name in names)
                    or set(modalities) != {"state_history", "command_history"}
                    or any(sensor.shape != (rows, 7) or sensor.dtype != "float32" for sensor in modalities.values())
                    or spec.state_dim != 0 or horizon <= 0 or width != 7):
                raise OrchestralBridgeError("Unsupported two-camera temporal joint contract")
            self._camera_names = mapping
            self.identity.update(camera_mapping=mapping, state_dim=7, action_dim=width,
                                 action_horizon=horizon, history_rows=rows, policy_adapter=self.policy_adapter)
            return
        if any(tuple(offsets) != (0,) for offsets in history.values()):
            raise OrchestralBridgeError(
                "YAM supplies current camera frames only; this deployment requires camera history"
            )
        contract = SimpleNamespace(
            inputs=[SimpleNamespace(name=name, modality="image", shape=(h, w, 3),
                                    dtype="uint8", layout="HWC")
                    for name, (h, w) in spec.cameras.items()] +
                   [SimpleNamespace(name="state", modality="state", shape=(spec.state_dim,))],
            outputs={"actions": {"shape": list(spec.action_shape)}},
            declared={}, resolution="resolved",
        )
        if getattr(spec, "modalities", {}):
            raise OrchestralBridgeError("YAM cannot supply additional deployment modalities")
        if self.policy_adapter == DECLARED_ADAPTER:
            roles = set(CAMERA_KEYS)
            if not self.camera_map:
                self.camera_map = {name: _camera_role(name) for name in spec.cameras}
            if set(self.camera_map) != set(spec.cameras) or not set(self.camera_map.values()) <= roles \
                    or len(set(self.camera_map.values())) != len(self.camera_map):
                raise OrchestralBridgeError(
                    f"the camera map must give each image input {sorted(spec.cameras)} its own rig camera "
                    f"from {sorted(roles)}; got {self.camera_map}")
            self._camera_names = {role: name for name, role in self.camera_map.items()}
            horizon, width = spec.action_shape
            camera_inputs = {
                role: {"height": int(spec.cameras[name][0]), "width": int(spec.cameras[name][1]), "layout": "HWC"}
                for role, name in self._camera_names.items()
            }
            self.identity.update(camera_inputs=camera_inputs, camera_mapping=self._camera_names,
                                 state_dim=spec.state_dim, action_dim=width,
                                 action_horizon=horizon, policy_adapter=self.policy_adapter)
            return
        geometry = _checkpoint_geometry(
            contract, self.policy_adapter, allow_camera_subset=self.allow_camera_subset,
        )
        self._camera_names = geometry["camera_mapping"]
        if self.policy_adapter == "pi05_yam_red_cap" and (
            geometry["state_dim"] != 7 or geometry["action_dim"] != 7
            or geometry["action_horizon"] != 15
        ):
            raise OrchestralBridgeError("pi05_yam_red_cap requires 7 state values and a 15x7 action chunk")
        self.identity.update(geometry, policy_adapter=self.policy_adapter)

    def open(self):
        if self._session is not None:
            return dict(self.identity)
        with _startup_step("loading the SDK and credentials"):
            from orchestral import Deployment, Orchestral

            client = Orchestral()
            if os.environ.get("ORCHESTRAL_BRIDGE_IPV4") == "1":
                import httpx
                from orchestral.core.lean_httpx import tls_verify_for

                # Scope this to the SDK's control-plane HTTP client. Tailscale
                # and QUIC use their own transports.
                original = client._http
                client._http = httpx.Client(
                    base_url=original.base_url,
                    headers=original.headers,
                    timeout=original.timeout,
                    transport=httpx.HTTPTransport(
                        local_address="0.0.0.0", verify=tls_verify_for(client.base_url),
                    ),
                )
                original.close()
        try:
            # A managed Session needs the signed Grant, which already carries
            # the model contract. Construct a reference so the SDK can request
            # that Grant directly and refresh it when the Session reconnects.
            deployment = Deployment({"name": f"deployments/{self.deployment_id}"}, client)
            with _startup_step(f"requesting the Grant and validating the model contract for {self.deployment_id}"):
                self._configure(deployment.io_spec)
            with _startup_step(f"opening the {self.observation_encoding} Session"), _quic_snapshots():
                encoder = "mjpeg" if self.observation_encoding == "jpeg" else "h264"
                session = deployment.session(
                    instruction=self.instruction or "",
                    encoder=encoder,
                    **_session_codec_kwargs(deployment.session, encoder),
                )
        except BaseException:
            client._http.close()
            raise
        self._client, self._session = client, session
        self._start_route_sampling(session)
        self.identity.update(deployment_id=self.deployment_id, session_id=session.session_id,
                             model_ref=session.grant.model_id, base_url=client.base_url,
                             observation_encoding=self.observation_encoding)
        return dict(self.identity)

    def supports_committed_actions(self):
        if self._session is None:
            raise OrchestralBridgeError("Orchestral session is not open")
        session = self._session
        query = getattr(type(session), "supports_committed_actions", None)
        if query is not None and session.supports_committed_actions:
            return True

        # Older Workers echo ORC6 even when their model supports prefixes.
        # Verify through an actual Prediction before opening CAN on those Workers.
        exchange = getattr(session._transport, "_exchange_codec_selection", None)
        reply = exchange(b"ORC6") if exchange is not None else None
        if reply == b"ORC6\x01":
            return True
        if reply != b"ORC6" or self.policy_adapter != "pi05_yam_red_cap":
            return False

        import numpy as np

        image = np.zeros((16, 16, 3), dtype=np.uint8)
        prefix = [[0.01, -0.02, 0.03, -0.04, 0.05, -0.06, 0.25]]
        with _startup_step("verifying a committed action on the Worker before motor startup"):
            try:
                self.act(
                    {key: image for key in CAMERA_KEYS},
                    [0.0] * 6 + [0.5],
                    instruction=self.instruction or "Pick up the red lid from the conveyor belt.",
                    noise_seed=0,
                    committed_actions=prefix,
                )
            finally:
                self.begin_episode()
        return True

    @property
    def session(self):
        if self._session is None:
            raise OrchestralBridgeError("Orchestral session is not open")
        return self._session

    def prepare_camera(self, role, image):
        return _checkpoint_pixels(image, self.identity["camera_inputs"][role])

    def predict_inputs(self, images, state, *, cameras_prepared=False):
        """Map rig cameras and state into a prediction and keep its reference pose."""
        import numpy as np
        missing = missing_cameras(images, self._camera_names)
        if missing:
            raise OrchestralBridgeError(f"Orchestral observation is missing camera bytes: {missing}")
        if len(state) != self.identity["state_dim"]:
            raise OrchestralBridgeError(f"Orchestral endpoint state must be {self.identity['state_dim']} floats, got {len(state)}")
        inputs = {name: images[key] if cameras_prepared else self.prepare_camera(key, images[key])
                  for key, name in self._camera_names.items()}
        query_state = np.asarray(state, dtype=np.float32).copy()
        if query_state.shape != (self.identity["state_dim"],) or not np.isfinite(query_state).all():
            raise OrchestralBridgeError("state must be a finite vector matching the endpoint")
        inputs["state"] = query_state.copy()
        if self.policy_adapter == "pi05_yam_red_cap":
            inputs["state"][6] = 1.0 - np.clip(query_state[6], 0.0, 1.0)
        return inputs, query_state

    def robot_actions(self, actions, query_state):
        """Convert policy rows to absolute robot targets."""
        import numpy as np

        actions = np.array(actions, dtype=np.float32, copy=True)
        if actions.shape[-1:] != (self.identity["action_dim"],) or not np.isfinite(actions).all():
            raise OrchestralBridgeError("actions must be finite and match the endpoint width")
        if self.policy_adapter == "pi05_yam_red_cap":
            actions[..., :6] += query_state[:6]
            actions[..., 6] = np.clip(1.0 - actions[..., 6], 0.0, 1.0)
        return actions

    def act(self, images, state, instruction=None, noise_seed=None, committed_actions=None):
        import numpy as np
        from dataclasses import asdict
        if self._session is None:
            raise OrchestralBridgeError("Orchestral session is not open")
        if redial_session_transport(self._session):
            self._episode_start = True
        inputs, query_state = self.predict_inputs(images, state)
        prefix = None
        executed_prefix = None
        if committed_actions is not None:
            prefix = np.array(committed_actions, dtype=np.float32, copy=True)
            max_prefix = self.identity["action_horizon"]
            if self.policy_adapter not in {TOOL_POSE_MATRIX_ADAPTER, PRAXIS_HOLESAW_BIMANUAL,
                                           TOOL_POSE_ADAPTER, TOOL_POSE_QUAT_ADAPTER}:
                max_prefix -= 1
            if (prefix.ndim != 2 or prefix.shape[1] != self.identity["action_dim"]
                    or not 0 < len(prefix) <= max_prefix
                    or not np.isfinite(prefix).all()):
                raise OrchestralBridgeError("Committed actions must be a finite prefix within the action horizon")
            if self.policy_adapter == "pi05_yam_red_cap":
                # Undo the same adapter used for each returned plan, using
                # this request's observation as the origin for joint deltas.
                prefix[:, :6] -= query_state[:6]
                prefix[:, 6] = 1.0 - prefix[:, 6]
            if self.policy_adapter == GR00T_YAM_ADAPTER:
                executed_prefix = prefix.copy()
                prefix = gr00t_conditioning_prefix(prefix)
        started_ns = time.time_ns()
        started_at = time.monotonic_ns()
        with _quic_snapshots():
            result = self._session.predict(
                inputs=inputs, instruction=instruction or self.instruction,
                episode_start=self._episode_start, noise_seed=noise_seed,
                **({"committed_actions": prefix} if prefix is not None else {}),
            )
        completed_ns = time.time_ns()
        elapsed_us = (time.monotonic_ns() - started_at) // 1000
        transport = self._prediction_transport(started_ns, completed_ns, elapsed_us)
        self._episode_start = False
        actions = np.asarray(result.actions, dtype=np.float32).copy()
        if actions.shape != (self.identity["action_horizon"], self.identity["action_dim"]) or not np.isfinite(actions).all():
            raise OrchestralBridgeError("actions must be finite and match the endpoint shape")
        if prefix is not None and executed_prefix is not None:
            if not np.array_equal(actions[:len(prefix)], prefix):
                raise OrchestralBridgeError("the Worker did not preserve the committed action prefix")
            actions[:len(prefix)] = executed_prefix
        actions = self.robot_actions(actions, query_state)
        timings = asdict(result.timings)
        return {"actions": actions.tolist(), "horizon": len(actions),
                "action_space": self.policy_adapter if self.policy_adapter in {TOOL_POSE_ADAPTER, TOOL_POSE_MATRIX_ADAPTER, PRAXIS_HOLESAW_BIMANUAL, TOOL_POSE_QUAT_ADAPTER, DECLARED_ADAPTER} else ACTION_SPACE,
                "telemetry": {**timings, "server_infer_ms": result.timings.accel_exec_us / 1000,
                              "trace_id": result.trace_id or getattr(self._session, "last_predict_trace_id", ""),
                              "request_bytes": transport.get("client_transaction", {}).get("request_bytes"),
                              "transport_diagnostics": transport,
                              "noise_scheme": (
                                  "praxis-seeded-normal" if self.policy_adapter in {TOOL_POSE_MATRIX_ADAPTER, PRAXIS_HOLESAW_BIMANUAL}
                                  else NOISE_SCHEME
                              ) if noise_seed is not None else None,
                              "noise_seed_acknowledged": noise_seed is not None},
                "binding": None, "safety_signal": None}

    def begin_episode(self):
        if self._session is None:
            raise OrchestralBridgeError("begin_episode requested before open")
        self._episode_start = True
        return True

    def close(self, success=True):
        self._route_stop.set()
        route_thread, self._route_thread = self._route_thread, None
        if route_thread is not None:
            route_thread.join(timeout=0.3)
        session, self._session = self._session, None
        client, self._client = self._client, None
        try:
            if session is not None:
                predict_lock = getattr(session, "_predict_lock", None)
                transport = getattr(session, "_transport", None)
                if (predict_lock is not None and callable(getattr(predict_lock, "locked", None))
                        and predict_lock.locked() and callable(getattr(transport, "close", None))):
                    # Unblock an abandoned background predict() before session.close() waits on _predict_lock.
                    transport.close()
                session.close()
        finally:
            if client is not None:
                client._http.close()


class OrchestralDirectHost(OrchestralSessionHost):
    """A standalone Orchestral ConnectGrant session."""

    def __init__(self, *, grant, instruction=None, timeout_sec=None,
                 observation_encoding="h264", h264_crf=None, policy_adapter="identity",
                 allow_camera_subset=False, camera_map=None):
        super().__init__(deployment_id="self-hosted", instruction=instruction,
                         observation_encoding=observation_encoding, policy_adapter=policy_adapter,
                         allow_camera_subset=allow_camera_subset, camera_map=camera_map)
        if h264_crf is not None:
            raise OrchestralBridgeError("Orchestral does not expose h264_crf; unset this option")
        self._grant_path = grant

    def open(self):
        if self._session is not None:
            return dict(self.identity)
        from orchestral import ConnectGrant, Session
        path = Path(self._grant_path).expanduser()
        if path.stat().st_mode & 0o077:
            raise OrchestralBridgeError(f"Orchestral grant {path} is group/world readable; chmod 600 it")
        grant = ConnectGrant.from_token(path.read_text().strip())
        self._configure(grant.io_spec)
        with _quic_snapshots():
            encoder = "mjpeg" if self.observation_encoding == "jpeg" else "h264"
            session = Session(
                grant,
                instruction=self.instruction or "",
                encoder=encoder,
                **_session_codec_kwargs(Session, encoder),
            )
        self._session = session
        self._start_route_sampling(session)
        self.identity.update(deployment_id=grant.deployment_id, session_id=session.session_id,
                             observation_encoding=self.observation_encoding)
        return dict(self.identity)


def _jsonable(value: Any) -> Any:
    """Reduce SDK payloads to JSON the parent process can read back verbatim.

    Non-finite floats (e.g. a runtime-reported ``inf`` rate) are flattened to
    ``None`` rather than left for ``json.dumps(allow_nan=False)`` to reject —
    telemetry must never be able to kill the bridge mid-run.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


# ---------------------------------------------------------------------------
# stdio server (child process)
# ---------------------------------------------------------------------------


def _handle(host_ref: Dict[str, Any], header: Dict[str, Any], buffers: List[bytes]) -> Dict[str, Any]:
    op = header.get("op")
    host: Optional[OrchestralSessionHost] = host_ref.get("host")
    if op == "open":
        if host is not None:
            raise OrchestralBridgeError("a Orchestral session is already open on this bridge")
        observation_encoding = header.get("observation_encoding") or "h264"
        if header.get("grant"):
            host = OrchestralDirectHost(
                grant=header["grant"],
                instruction=header.get("instruction"),
                timeout_sec=header.get("timeout_sec"),
                observation_encoding=observation_encoding,
                policy_adapter=header.get("policy_adapter", "identity"),
                h264_crf=header.get("h264_crf"),
            )
        else:
            host = OrchestralSessionHost(
                deployment_id=header["deployment_id"],
                instruction=header.get("instruction"),
                observation_encoding=observation_encoding,
                policy_adapter=header.get("policy_adapter", "identity"),
            )
        identity = host.open()
        host_ref["host"] = host
        return {"ok": True, "identity": identity}
    if op == "act":
        if host is None:
            raise OrchestralBridgeError("act requested before open")
        frame_index = header.get("frames")
        if frame_index:
            images = {
                key: raw_frame_array(buffers[int(spec["buffer"])], spec)
                for key, spec in frame_index.items()
            }
        else:
            image_index = header.get("images") or {}
            images = {key: buffers[int(index)] for key, index in image_index.items()}
        return {
            "ok": True,
            "prediction": host.act(
                images,
                header.get("state") or [],
                instruction=header.get("instruction"),
                noise_seed=header.get("noise_seed"),
                committed_actions=header.get("committed_actions"),
            ),
        }
    if op == "supports_committed_actions":
        if host is None:
            raise OrchestralBridgeError("capability query requested before open")
        return {"ok": True, "supported": host.supports_committed_actions()}
    if op == "begin_episode":
        if host is None:
            raise OrchestralBridgeError("begin_episode requested before open")
        return {"ok": True, "honoured": host.begin_episode()}
    if op == "close":
        if host is not None:
            host.close(success=bool(header.get("success", True)))
            host_ref["host"] = None
        return {"ok": True}
    if op == "ping":
        try:
            import orchestral  # noqa: F401
            import PIL.Image  # noqa: F401

            orchestral_importable = True
        except ImportError:
            orchestral_importable = False
        return {
            "ok": True,
            "executable": sys.executable,
            "python_version": sys.version.split()[0],
            "orchestral_importable": orchestral_importable,
        }
    raise OrchestralBridgeError(f"unknown Orchestral bridge op {op!r}")


def _preflight(argv: Sequence[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Open an Orchestral Session without opening cameras or CAN.")
    parser.add_argument("--check-deployment", required=True, metavar="ID")
    parser.add_argument("--policy-adapter", choices=("identity", "pi05_yam_red_cap"), default="identity")
    parser.add_argument("--observation-encoding", choices=OBSERVATION_ENCODINGS, default="h264")
    args = parser.parse_args(argv)
    host = OrchestralSessionHost(
        deployment_id=args.check_deployment,
        policy_adapter=args.policy_adapter,
        observation_encoding=args.observation_encoding,
    )
    try:
        identity = host.open()
        host.close(success=False)
    except Exception as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Session ready for {args.check_deployment}: "
        f"{identity['state_dim']} state values, "
        f"{identity['action_horizon']}x{identity['action_dim']} actions"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Serve bridge requests on stdin/stdout or run a standalone preflight."""
    args = sys.argv[1:] if argv is None else argv
    if args:
        return _preflight(args)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    host_ref: Dict[str, Any] = {"host": None}
    try:
        while True:
            try:
                header, buffers = read_frame(stdin)
            except EOFError:
                break
            except KeyboardInterrupt:
                # Ctrl-C reaches this subprocess directly (same process
                # group as the parent launcher). Exit quietly through the
                # same path as a closed pipe instead of an unhandled
                # traceback; ``finally`` below still closes the host.
                break
            try:
                response = _handle(host_ref, header, buffers)
            except KeyboardInterrupt:
                # Same as the idle-read case above: Ctrl-C can also land
                # mid-request (e.g. inside an in-flight network act()).
                # Exit quietly rather than propagate a raw traceback; the
                # parent already treats an interrupted request as failed.
                break
            except Exception as exc:  # noqa: BLE001 - reported to the parent
                response = {
                    "ok": False,
                    "error": str(exc) or exc.__class__.__name__,
                    "error_type": exc.__class__.__name__,
                }
            # Echo the request id so the parent can never pair a late reply
            # with a later observation.
            response["request_id"] = header.get("request_id")
            try:
                write_frame(stdout, response)
            except (TypeError, ValueError) as exc:
                # A response payload that cannot be JSON-encoded (e.g. a
                # non-finite float that slipped past ``_jsonable``) must not
                # kill this process — the caller degrades to a failed request,
                # not a dead session.
                write_frame(
                    stdout,
                    {
                        "ok": False,
                        "error": f"Orchestral bridge could not encode its response: {exc}",
                        "error_type": exc.__class__.__name__,
                        "request_id": header.get("request_id"),
                    },
                )
    finally:
        host = host_ref.get("host")
        if host is not None:
            try:
                host.close(success=False)
            except Exception:  # noqa: BLE001 - teardown is best effort
                pass
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
