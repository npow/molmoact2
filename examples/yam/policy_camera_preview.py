#!/usr/bin/env python3
"""Camera-only MolmoAct2 input preview for the physical YAM setup.

This program deliberately imports neither ``i2rt`` nor any robot/CAN code.
It opens the three V4L2 devices from a physical YAM config, then displays them
in the *same semantic order* passed to MolmoAct2:

``[top_cam (front_camera), left_cam (left_camera), right_cam (right_camera)]``.

Use it before a rollout to check the two things a technical camera preflight
cannot infer: that ``top_cam`` visibly contains both the red lid and black
box, and that each wrist view is assigned to the intended physical arm.

Example (from the MolmoAct2 checkout)::

    PYTHONPATH=examples/yam /home/npow/molmoact2-venv/bin/python \
      examples/yam/policy_camera_preview.py \
      --config examples/yam/configs/yam_right_primary.yaml \
      --host 0.0.0.0 --port 9092

Open ``http://<Jetson-IP>:9092`` in a browser.  The process has no motor
handles; Ctrl-C only releases its V4L2 camera devices.
"""

from __future__ import annotations

import argparse
import html
import logging
import signal
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from gello_min.v4l2_camera import V4L2Camera
from omegaconf import OmegaConf

LOGGER = logging.getLogger("yam.policy_camera_preview")
EXPECTED_SHAPE = (360, 640, 3)
MIN_MEAN_LUMA = 15.0
MAX_MEAN_LUMA = 240.0
MAX_CLIPPED_WHITE_FRACTION = 1.0
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

# Ordered from most specific to most generic so exact policy/config names win
# over short aliases like "left" or "top".
OVERLAY_SLOT_ALIASES: dict[str, tuple[str, ...]] = {
    "top_cam": (
        "top_cam",
        "front_camera",
        "observation.images.top_cam",
        "observation.images.front_camera",
        "observation.images.top",
        "observation.images.middle",
        "observation.images.front",
        "observation.images.camera_front",
        "front_rgb",
        "top",
        "middle",
        "front",
        "camera_front",
    ),
    "left_cam": (
        "left_cam",
        "left_camera",
        "observation.images.left_cam",
        "observation.images.left_camera",
        "observation.images.left",
        "observation.images.left_wrist",
        "observation.images.wrist_left",
        "observation.images.camera_left",
        "left_rgb",
        "left_wrist",
        "wrist_left",
        "left",
        "camera_left",
    ),
    "right_cam": (
        "right_cam",
        "right_camera",
        "observation.images.right_cam",
        "observation.images.right_camera",
        "observation.images.right",
        "observation.images.right_wrist",
        "observation.images.wrist_right",
        "observation.images.camera_right",
        "right_rgb",
        "right_wrist",
        "wrist_right",
        "right",
        "camera_right",
    ),
}


@dataclass(frozen=True)
class PolicyCameraSlot:
    """One model image slot and the physical config field that supplies it."""

    model_key: str
    config_key: str
    title: str
    operator_check: str


# This is intentionally kept next to the UI rather than inferred from config
# iteration order.  It mirrors MolmoActLocal.inference exactly:
# ``top_cam=front_camera_rgb, left_cam=left_camera_rgb,
# right_cam=right_camera_rgb``.
POLICY_CAMERA_SLOTS: tuple[PolicyCameraSlot, ...] = (
    PolicyCameraSlot(
        model_key="top_cam",
        config_key="front_camera",
        title="TOP — static overhead scene",
        operator_check="Both the red lid and black box must be clearly visible and not washed out.",
    ),
    PolicyCameraSlot(
        model_key="left_cam",
        config_key="left_camera",
        title="LEFT — left wrist view",
        operator_check="Confirm this is the physical LEFT arm's wrist/workspace view.",
    ),
    PolicyCameraSlot(
        model_key="right_cam",
        config_key="right_camera",
        title="RIGHT — right wrist view",
        operator_check="Confirm this is the physical RIGHT arm's wrist/workspace view.",
    ),
)


@dataclass(frozen=True)
class CameraSpec:
    slot: PolicyCameraSlot
    device: str


@dataclass(frozen=True)
class EncodedFrame:
    jpeg: bytes
    captured_at: float
    quality: dict[str, object]


def load_policy_camera_specs(config_path: Path) -> tuple[CameraSpec, ...]:
    """Load the fixed model-slot mapping from a physical YAML config only.

    This parser does not instantiate a robot.  Requiring all three camera
    fields is deliberate: the checkpoint always consumes three images, and a
    black placeholder is not a valid physical preflight result.
    """

    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(config, Mapping):
        raise TypeError(f"Expected mapping at root of {config_path}")
    try:
        cameras = config["sensors"]["cameras"]  # type: ignore[index]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{config_path} has no sensors.cameras mapping") from exc
    if not isinstance(cameras, Mapping):
        raise TypeError(f"{config_path} has invalid sensors.cameras")

    specs = []
    for slot in POLICY_CAMERA_SLOTS:
        raw_spec = cameras.get(slot.config_key)
        if not isinstance(raw_spec, Mapping):
            raise TypeError(f"{slot.config_key} missing from {config_path}")
        if not bool(raw_spec.get("enabled", True)):
            raise ValueError(
                f"{slot.config_key} is disabled in {config_path}; all three MolmoAct2 image slots are required"
            )
        device = str(raw_spec.get("device_id", ""))
        if not device.startswith("/dev/"):
            raise ValueError(
                f"{slot.config_key}.device_id={device!r}; the preview requires a stable V4L2 /dev/ path"
            )
        specs.append(CameraSpec(slot=slot, device=device))
    return tuple(specs)


def frame_quality(image: np.ndarray) -> dict[str, object]:
    """Return the same inexpensive technical checks used before motor enable.

    A pass says the frame is fresh-looking, correctly shaped RGB and not
    grossly over/under-exposed.  It cannot determine task semantics; the page
    explicitly leaves lid/box and wrist-side verification to the operator.
    """

    image = np.asarray(image)
    shape_ok = image.shape == EXPECTED_SHAPE and image.dtype == np.uint8
    if image.ndim == 3 and image.shape[-1] == 3:
        luma = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
        mean_luma: float | None = float(np.mean(luma))
        clipped_white: float | None = float(np.mean(np.all(image >= 250, axis=-1)))
    else:
        mean_luma = None
        clipped_white = None
    exposure_ok = (
        mean_luma is not None
        and clipped_white is not None
        and MIN_MEAN_LUMA <= mean_luma <= MAX_MEAN_LUMA
        and clipped_white <= MAX_CLIPPED_WHITE_FRACTION
    )
    return {
        "shape": list(image.shape),
        "dtype": str(image.dtype),
        "mean_luma": None if mean_luma is None else round(mean_luma, 1),
        "clipped_white_fraction": None if clipped_white is None else round(clipped_white, 4),
        "technical_ready": bool(shape_ok and exposure_ok),
        "reason": (
            "ready"
            if shape_ok and exposure_ok
            else (
                f"expected uint8 {EXPECTED_SHAPE}, got {image.dtype} {image.shape}"
                if not shape_ok
                else "exposure outside preflight range"
            )
        ),
    }


def _annotate_frame(image: np.ndarray, spec: CameraSpec, quality: Mapping[str, object]) -> np.ndarray:
    """Make a screenshot self-describing even outside the web UI."""

    bgr = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)
    color = (50, 205, 50) if quality["technical_ready"] else (0, 165, 255)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 54), (20, 20, 20), thickness=-1)
    cv2.putText(bgr, spec.slot.model_key, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(
        bgr,
        spec.slot.title,
        (12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return bgr


def _encode_overlay_jpeg(bgr: np.ndarray, jpeg_quality: int) -> bytes:
    """Resize a BGR reference frame to the policy slot shape and encode as JPEG."""

    target_h, target_w = EXPECTED_SHAPE[0], EXPECTED_SHAPE[1]
    if bgr.shape[0] != target_h or bgr.shape[1] != target_w:
        bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise RuntimeError("OpenCV JPEG encoding failed for overlay frame")
    return bytes(encoded)


def _read_image_bgr(path: Path) -> np.ndarray:
    """Read an image file as a BGR uint8 array."""

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode reference image: {path}")
    return bgr


def _read_video_frame_bgr(video_path: Path, frame_idx: int) -> np.ndarray:
    """Read a single frame from an MP4 video file as a BGR uint8 array."""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Failed to open reference video: {video_path}")
    try:
        if frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Failed to read frame {frame_idx} from {video_path}")
        return frame
    finally:
        cap.release()


def _find_dir_slot_image(overlay_dir: Path, aliases: tuple[str, ...]) -> Path | None:
    """Find a reference image file or first image in a slot subdirectory."""

    files_by_stem: dict[str, Path] = {}
    dirs_by_name: dict[str, Path] = {}
    for entry in sorted(overlay_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            files_by_stem.setdefault(entry.stem.lower(), entry)
        elif entry.is_dir():
            dirs_by_name.setdefault(entry.name.lower(), entry)

    for alias in aliases:
        key = alias.lower()
        if key in files_by_stem:
            return files_by_stem[key]
        if key in dirs_by_name:
            images = sorted(
                (p for p in dirs_by_name[key].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                key=lambda p: p.name.lower(),
            )
            if images:
                return images[0]
    return None


def load_overlay_dir(overlay_dir: Path, jpeg_quality: int = 80) -> dict[str, bytes]:
    """Load per-slot training reference JPEGs from a directory of images or slot subdirs."""

    if not overlay_dir.is_dir():
        raise ValueError(f"Overlay directory does not exist: {overlay_dir}")

    overlays: dict[str, bytes] = {}
    for slot in POLICY_CAMERA_SLOTS:
        image_path = _find_dir_slot_image(overlay_dir, OVERLAY_SLOT_ALIASES[slot.model_key])
        if image_path is not None:
            overlays[slot.model_key] = _encode_overlay_jpeg(_read_image_bgr(image_path), jpeg_quality)

    if not overlays:
        raise ValueError(f"No matching camera reference images found in {overlay_dir}")
    return overlays


def _find_dataset_slot_video(dataset_dir: Path, aliases: tuple[str, ...], episode: int) -> Path | None:
    """Locate a LeRobot v2/v3 episode video matching one of the slot aliases."""

    videos_dir = dataset_dir / "videos"
    if not videos_dir.is_dir():
        return None

    for alias in aliases:
        v2_matches = sorted(videos_dir.glob(f"chunk-*/{alias}/episode_{episode:06d}.mp4"))
        if v2_matches:
            return v2_matches[0]
        v3_matches = sorted(videos_dir.glob(f"{alias}/chunk-*/file-*.mp4"))
        if v3_matches:
            return v3_matches[0]
        fallback = sorted(videos_dir.rglob(f"{alias}/*.mp4"))
        if fallback:
            return fallback[0]
    return None


def load_overlay_dataset(
    dataset_dir: Path,
    episode: int = 0,
    frame_idx: int = 0,
    jpeg_quality: int = 80,
) -> dict[str, bytes]:
    """Load per-slot training reference JPEGs from a local LeRobot or rollout dataset."""

    if not dataset_dir.is_dir():
        raise ValueError(f"Overlay dataset directory does not exist: {dataset_dir}")

    overlays: dict[str, bytes] = {}
    for slot in POLICY_CAMERA_SLOTS:
        video_path = _find_dataset_slot_video(dataset_dir, OVERLAY_SLOT_ALIASES[slot.model_key], episode)
        if video_path is not None:
            bgr = _read_video_frame_bgr(video_path, frame_idx)
            overlays[slot.model_key] = _encode_overlay_jpeg(bgr, jpeg_quality)

    if overlays:
        return overlays

    # Fall back to raw rollout / image directory layout (e.g., front_rgb/*.png).
    return load_overlay_dir(dataset_dir, jpeg_quality=jpeg_quality)


class PolicyCameraPreview:
    """Own only configured V4L2 cameras and make policy-slot frames available."""

    def __init__(
        self,
        specs: Sequence[CameraSpec],
        fps: float,
        jpeg_quality: int,
        overlay_jpegs: Mapping[str, bytes] | None = None,
        overlay_alpha: float = 0.5,
    ) -> None:
        self._specs = tuple(specs)
        self._fps = float(fps)
        self._jpeg_quality = int(jpeg_quality)
        self._overlay_jpegs: dict[str, bytes] = dict(overlay_jpegs or {})
        self._overlay_alpha = float(overlay_alpha)
        self._cameras: dict[str, V4L2Camera] = {}
        self._frames: dict[str, EncodedFrame] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._encode_thread: threading.Thread | None = None

    @property
    def specs(self) -> tuple[CameraSpec, ...]:
        return self._specs

    @property
    def overlay_alpha(self) -> float:
        return self._overlay_alpha

    def has_overlay(self, model_key: str) -> bool:
        return model_key in self._overlay_jpegs

    def overlay_frame(self, model_key: str) -> bytes | None:
        return self._overlay_jpegs.get(model_key)

    def start(self) -> None:
        try:
            for spec in self._specs:
                self._cameras[spec.slot.model_key] = V4L2Camera(
                    spec.device,
                    width=EXPECTED_SHAPE[1],
                    height=EXPECTED_SHAPE[0],
                    fps=max(1, min(5, round(self._fps))),
                )
        except Exception:
            self.close()
            raise
        self._encode_thread = threading.Thread(
            target=self._encode_loop,
            name="yam_policy_camera_preview_encoder",
            daemon=True,
        )
        self._encode_thread.start()

    def _encode_loop(self) -> None:
        period_sec = 1.0 / self._fps
        params = [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        by_key = {spec.slot.model_key: spec for spec in self._specs}
        while not self._stop_event.is_set():
            started = time.monotonic()
            for model_key, camera in self._cameras.items():
                try:
                    rgb, _ = camera.read()
                    quality = frame_quality(rgb)
                    bgr = _annotate_frame(rgb, by_key[model_key], quality)
                    ok, encoded = cv2.imencode(".jpg", bgr, params)
                    if not ok:
                        raise RuntimeError("OpenCV JPEG encoding failed")
                    with self._lock:
                        self._frames[model_key] = EncodedFrame(
                            jpeg=bytes(encoded), captured_at=time.time(), quality=quality
                        )
                        self._errors.pop(model_key, None)
                except Exception as exc:  # noqa: BLE001 -- keep other feeds visible
                    with self._lock:
                        self._errors[model_key] = str(exc)
            self._stop_event.wait(max(0.0, period_sec - (time.monotonic() - started)))

    def frame(self, model_key: str) -> EncodedFrame:
        with self._lock:
            result = self._frames.get(model_key)
            error = self._errors.get(model_key)
        if result is None:
            raise HTTPException(status_code=503, detail=error or "waiting for first frame")
        return result

    def status(self) -> dict[str, dict[str, object]]:
        now = time.time()
        with self._lock:
            return {
                spec.slot.model_key: {
                    "config_key": spec.slot.config_key,
                    "device": spec.device,
                    "frame_age_sec": (
                        None
                        if spec.slot.model_key not in self._frames
                        else round(now - self._frames[spec.slot.model_key].captured_at, 3)
                    ),
                    "error": self._errors.get(spec.slot.model_key),
                    "has_overlay": spec.slot.model_key in self._overlay_jpegs,
                    "quality": (
                        None
                        if spec.slot.model_key not in self._frames
                        else self._frames[spec.slot.model_key].quality
                    ),
                }
                for spec in self._specs
            }

    def close(self) -> None:
        self._stop_event.set()
        if self._encode_thread is not None:
            self._encode_thread.join(timeout=2.0)
            self._encode_thread = None
        for camera in self._cameras.values():
            camera.close()
        self._cameras = {}


def _page(
    specs: Sequence[CameraSpec],
    *,
    overlay_keys: frozenset[str] = frozenset(),
    overlay_alpha: float = 0.5,
) -> str:
    initial_pct = max(0, min(100, round(overlay_alpha * 100)))
    initial_opacity = f"{initial_pct / 100.0:.3f}"

    def _card_html(spec: CameraSpec) -> str:
        key = html.escape(spec.slot.model_key)
        overlay_img = ""
        if spec.slot.model_key in overlay_keys:
            overlay_img = (
                f'\n<img id="{key}-overlay" class="overlay-frame" '
                f'src="/overlay/{key}.jpg" alt="{key} training reference overlay" '
                f'style="opacity: {initial_opacity}">'
            )
        return (
            f'<section class="card"><h2>{key} <span>{html.escape(spec.slot.title)}</span></h2>\n'
            f'<p class="source">config: <code>{html.escape(spec.slot.config_key)}</code><br>'
            f'<code>{html.escape(spec.device)}</code></p>\n'
            f'<div class="frame-stack">\n'
            f'<img id="{key}" class="live-frame" alt="{key} policy image">{overlay_img}\n'
            f'</div>\n'
            f'<p class="quality" id="{key}-status">waiting for first frame…</p>\n'
            f'<p class="check">{html.escape(spec.slot.operator_check)}</p></section>'
        )

    cards = "\n".join(_card_html(spec) for spec in specs)
    overlay_controls = ""
    if overlay_keys:
        overlay_controls = (
            '<section id="overlay-controls">'
            '<span class="overlay-label">Training reference overlay:</span>'
            '<div class="overlay-presets">'
            f'<button type="button" data-alpha="0" class="{"active" if initial_pct == 0 else ""}">Live (0%)</button>'
            f'<button type="button" data-alpha="50" class="{"active" if initial_pct == 50 else ""}">50%</button>'
            f'<button type="button" data-alpha="100" class="{"active" if initial_pct == 100 else ""}">Ref (100%)</button>'
            "</div>"
            f'<input type="range" id="overlay-alpha" min="0" max="100" value="{initial_pct}" '
            'aria-label="Training reference overlay opacity">'
            f'<span id="overlay-alpha-value">{initial_pct}%</span>'
            "</section>"
        )
    model_keys = ", ".join(repr(spec.slot.model_key) for spec in specs)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>YAM policy camera preflight</title><style>
body {{ margin: 0; background: #111827; color: #f9fafb; font: 16px system-ui, sans-serif; }}
header {{ padding: 16px 22px; border-bottom: 1px solid #374151; }}
h1 {{ margin: 0; font-size: 22px; }} header p {{ margin: 6px 0 0; color: #cbd5e1; max-width: 1100px; }}
main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 16px; padding: 16px; }}
.card {{ background: #1f2937; border-radius: 10px; padding: 12px; min-width: 0; }}
h2 {{ margin: 0 0 7px; font: 700 18px ui-monospace, monospace; color: #67e8f9; }} h2 span {{ font: 500 14px system-ui; color: #e5e7eb; }}
.source, .quality {{ margin: 6px 0; color: #cbd5e1; font: 12px ui-monospace, monospace; overflow-wrap: anywhere; }}
.frame-stack {{ position: relative; width: 100%; aspect-ratio: 16 / 9; background: #030712; border-radius: 6px; overflow: hidden; }}
.frame-stack img {{ display: block; width: 100%; height: 100%; object-fit: contain; }}
.overlay-frame {{ position: absolute; inset: 0; pointer-events: none; }}
.check {{ margin: 9px 0 2px; color: #fef3c7; line-height: 1.35; }}
.ready {{ color: #86efac; }} .not-ready {{ color: #fbbf24; }}
#checklist {{ margin: 12px 22px 0; background: #172554; border: 1px solid #1d4ed8; border-radius: 8px; padding: 12px 16px; }}
#checklist b {{ color: #93c5fd; }} ul {{ margin: 7px 0 0; padding-left: 20px; }}
#overlay-controls {{ margin: 12px 22px 0; background: #1f2937; border: 1px solid #374151; border-radius: 8px; padding: 10px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }}
.overlay-label {{ font-weight: 600; color: #e5e7eb; }}
.overlay-presets {{ display: flex; gap: 6px; }}
.overlay-presets button {{ background: #374151; color: #f9fafb; border: 1px solid #4b5563; border-radius: 6px; padding: 5px 10px; font: 600 13px system-ui, sans-serif; cursor: pointer; }}
.overlay-presets button.active {{ background: #0284c7; border-color: #38bdf8; color: #ffffff; }}
#overlay-alpha {{ flex: 1; min-width: 180px; max-width: 340px; accent-color: #38bdf8; }}
#overlay-alpha-value {{ font: 600 13px ui-monospace, monospace; color: #67e8f9; min-width: 42px; }}
</style></head><body><header><h1>MolmoAct2 policy camera preflight</h1>
<p>Exact model image order: <code>[top_cam, left_cam, right_cam]</code>. This is camera-only: it never imports CAN or enables an arm.</p></header>
<section id="checklist"><b>Required visual check before a rollout:</b><ul><li><code>top_cam</code> contains the red lid and black box together.</li><li><code>left_cam</code> is physically the left wrist view.</li><li><code>right_cam</code> is physically the right wrist view.</li><li>Every card says technical ready; otherwise fix exposure/cabling before launching.</li></ul></section>
{overlay_controls}
<main>{cards}</main><script>
const keys = [{model_keys}];
const alphaSlider = document.getElementById('overlay-alpha');
const alphaValue = document.getElementById('overlay-alpha-value');
const presetButtons = Array.from(document.querySelectorAll('#overlay-controls button[data-alpha]'));
function setOverlayAlpha(rawPct) {{
  const pct = Math.max(0, Math.min(100, Math.round(Number(rawPct))));
  const opacity = (pct / 100).toFixed(3);
  for (const el of document.querySelectorAll('.overlay-frame')) el.style.opacity = opacity;
  if (alphaSlider) alphaSlider.value = String(pct);
  if (alphaValue) alphaValue.textContent = `${{pct}}%`;
  for (const btn of presetButtons) btn.classList.toggle('active', Number(btn.dataset.alpha) === pct);
}}
if (alphaSlider) {{
  alphaSlider.addEventListener('input', (event) => setOverlayAlpha(event.target.value));
  for (const btn of presetButtons) btn.addEventListener('click', () => setOverlayAlpha(btn.dataset.alpha));
}}
function statusText(item) {{
  if (item.error) return `ERROR: ${{item.error}}`;
  if (!item.quality) return 'waiting for first frame…';
  const q = item.quality;
  return `${{q.technical_ready ? 'TECHNICAL READY' : 'NOT READY'}} · ${{q.reason}} · ${{q.shape.join('×')}} · luma=${{q.mean_luma}} · white=${{q.clipped_white_fraction}} · age=${{item.frame_age_sec}}s`;
}}
async function refresh() {{
  const stamp = Date.now();
  for (const key of keys) document.getElementById(key).src = `/frame/${{key}}.jpg?t=${{stamp}}`;
  try {{
    const all = await (await fetch('/status', {{cache: 'no-store'}})).json();
    for (const key of keys) {{
      const el = document.getElementById(`${{key}}-status`); const item = all[key];
      el.textContent = statusText(item); el.className = 'quality ' + (item.quality?.technical_ready ? 'ready' : 'not-ready');
    }}
  }} catch (error) {{
    for (const key of keys) document.getElementById(`${{key}}-status`).textContent = `status unavailable: ${{error}}`;
  }}
  setTimeout(refresh, 250);
}}
refresh();
</script></body></html>"""


def make_app(preview: PolicyCameraPreview) -> FastAPI:
    app = FastAPI(title="YAM policy camera preflight", docs_url=None, redoc_url=None)
    known_keys = {spec.slot.model_key for spec in preview.specs}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        overlay_keys = frozenset(key for key in known_keys if preview.has_overlay(key))
        return _page(preview.specs, overlay_keys=overlay_keys, overlay_alpha=preview.overlay_alpha)

    @app.get("/frame/{model_key}.jpg")
    def frame(model_key: str) -> Response:
        if model_key not in known_keys:
            raise HTTPException(status_code=404, detail=f"unknown policy image slot {model_key!r}")
        result = preview.frame(model_key)
        return Response(
            content=result.jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/overlay/{model_key}.jpg")
    def overlay(model_key: str) -> Response:
        if model_key not in known_keys:
            raise HTTPException(status_code=404, detail=f"unknown policy image slot {model_key!r}")
        jpeg = preview.overlay_frame(model_key)
        if jpeg is None:
            raise HTTPException(status_code=404, detail=f"no overlay frame for slot {model_key!r}")
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/status")
    def status() -> dict[str, dict[str, object]]:
        return preview.status()

    return app


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("examples/yam/configs/yam_left_physical.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9092)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=None,
        help="Directory of training-reference images (per-slot files or subdirectories) to overlay.",
    )
    parser.add_argument(
        "--overlay-dataset",
        type=Path,
        default=None,
        help="Local LeRobot/rollout dataset directory from which to extract training-reference frames.",
    )
    parser.add_argument(
        "--overlay-episode",
        type=int,
        default=0,
        help="Episode index to sample when using --overlay-dataset (default: 0).",
    )
    parser.add_argument(
        "--overlay-frame",
        type=int,
        default=0,
        help="Frame index within the episode to sample when using --overlay-dataset (default: 0).",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.5,
        help="Initial training-reference overlay opacity in [0.0, 1.0] (default: 0.5).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("--jpeg-quality must be in [1, 100]")
    if args.overlay_dir is not None and args.overlay_dataset is not None:
        raise SystemExit("Specify at most one of --overlay-dir or --overlay-dataset")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise SystemExit("--overlay-alpha must be in [0.0, 1.0]")
    if args.overlay_episode < 0:
        raise SystemExit("--overlay-episode must be non-negative")
    if args.overlay_frame < 0:
        raise SystemExit("--overlay-frame must be non-negative")

    overlay_jpegs: dict[str, bytes] = {}
    if args.overlay_dir is not None:
        overlay_jpegs = load_overlay_dir(args.overlay_dir, jpeg_quality=args.jpeg_quality)
    elif args.overlay_dataset is not None:
        overlay_jpegs = load_overlay_dataset(
            args.overlay_dataset,
            episode=args.overlay_episode,
            frame_idx=args.overlay_frame,
            jpeg_quality=args.jpeg_quality,
        )

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    specs = load_policy_camera_specs(args.config)
    for spec in specs:
        print(
            f"[policy-camera-preview] {spec.slot.model_key} <- {spec.slot.config_key}: {spec.device}",
            flush=True,
        )
    if overlay_jpegs:
        loaded = ", ".join(sorted(overlay_jpegs))
        print(
            f"[policy-camera-preview] Training overlay loaded for: {loaded} (alpha={args.overlay_alpha:.2f})",
            flush=True,
        )
    preview = PolicyCameraPreview(
        specs,
        fps=args.fps,
        jpeg_quality=args.jpeg_quality,
        overlay_jpegs=overlay_jpegs,
        overlay_alpha=args.overlay_alpha,
    )

    def _request_stop(_signum: int, _frame: object) -> None:
        preview.close()

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    preview.start()
    print(f"[policy-camera-preview] Open: http://{args.host}:{args.port}", flush=True)
    print("[policy-camera-preview] Camera-only process; Ctrl-C releases V4L2 devices.", flush=True)
    try:
        uvicorn.run(make_app(preview), host=args.host, port=args.port, log_level="warning")
    finally:
        preview.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
