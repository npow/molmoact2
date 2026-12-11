"""Live-camera robot-free endpoint soak benchmark for YAM deployments."""

from __future__ import annotations

import csv
import json
import math
import threading
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import rollout_loop


def soak_endpoint(host, identity, args, *, left_config_path: str, placeholder_state_fn):
    """Continuously query a YAM endpoint from live cameras without opening robot CAN hardware."""
    import rerun as rr
    from gello_min.v4l2_camera import V4L2Camera
    from omegaconf import OmegaConf

    config = OmegaConf.to_container(OmegaConf.load(left_config_path), resolve=True)
    rig_cameras = {"top": "front_camera", "left": "left_camera", "right": "right_camera"}
    camera_mapping = identity["camera_mapping"]
    camera_configs = config["sensors"]["cameras"]
    duration = args.soak_hours * 3600.0
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    model_label = args.policy_family
    output_path = args.rrd.expanduser().resolve() if args.rrd else None
    metrics_path = (
        args.metrics.expanduser().resolve()
        if args.metrics
        else Path("yam_eval_runs/soak") / f"{model_label}_soak_{stamp}.metrics.csv"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = (
        output_path.with_suffix(".summary.json")
        if output_path is not None
        else metrics_path.with_suffix(".summary.json")
    )
    frame_counts = {name: 0 for name in camera_mapping.values()}
    count_lock = threading.Lock()
    cameras = {}
    latencies_ms = []
    server_ms = []
    session_ms = []
    outer_overhead_ms = []
    stage_values = {
        name: []
        for name in (
            "encode_ms",
            "network_ms",
            "worker_decode_ms",
            "worker_queue_ms",
            "model_ms",
            "worker_overhead_ms",
            "client_decode_ms",
            "stage_sum_ms",
            "stage_residual_ms",
        )
    }
    calls = errors = camera_errors = 0
    interrupted = False
    state = placeholder_state_fn(args.policy_family, identity["state_dim"])
    recording_start = time.monotonic()
    soak_started_at = None
    recording = rr.RecordingStream(f"yam_{model_label}_live_camera_soak") if output_path is not None else None
    print(
        f"[soak] {model_label} live camera input, no robot/CAN opened; fixed placeholder state, {args.soak_hours:g} h.",
        flush=True,
    )
    if recording is None:
        print(f"[soak] RRD disabled. Metrics: {metrics_path}", flush=True)
    else:
        print(f"[soak] RRD: {output_path}\n[soak] Metrics: {metrics_path}", flush=True)
    try:
        with recording if recording is not None else nullcontext():
            if recording is not None:
                recording.save(
                    output_path,
                    default_blueprint=rollout_loop.record_blueprint(
                        {name: name for name in camera_mapping.values()}
                    ),
                )
                recording.log(
                    "/task/soak",
                    rr.TextDocument(
                        f"# {model_label} endpoint soak\n\n"
                        f"Deployment: `{args.deployment}`\n\n"
                        f"Duration: {args.soak_hours:g} hours. Live cameras; fixed placeholder robot state. "
                        "No robot or CAN interface is opened.",
                        media_type="text/markdown",
                    ),
                    static=True,
                )
            try:
                for role, model_name in camera_mapping.items():
                    camera_key = rig_cameras[role]
                    camera_config = camera_configs[camera_key]
                    if not camera_config.get("enabled", True):
                        raise RuntimeError(f"Required live camera {camera_key} is disabled in {left_config_path}")
                    cameras[role] = V4L2Camera(
                        str(camera_config["device_id"]),
                        width=int(camera_config.get("width", 640)),
                        height=int(camera_config.get("height", 480)),
                        fps=int(camera_config.get("fps", 30)),
                        frame_callback=(
                            lambda frame, timestamp, role=role, model_name=model_name: rollout_loop.record_camera_frame(
                                recording,
                                {role: model_name},
                                frame_counts,
                                count_lock,
                                recording_start,
                                role,
                                frame,
                                timestamp,
                            )
                        )
                        if recording is not None
                        else None,
                    )
                for role, camera in cameras.items():
                    camera.read()
                    print(f"[soak] Live {role} camera ready.", flush=True)

                started_at = time.monotonic()
                soak_started_at = started_at
                deadline = started_at + duration
                last_report = started_at
                print("[soak] Starting back-to-back predictions; Ctrl+C stops early.", flush=True)
                with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
                    writer = csv.writer(metrics_file)
                    writer.writerow(
                        (
                            "call",
                            "elapsed_sec",
                            "result",
                            "client_ms",
                            "session_total_ms",
                            "encode_ms",
                            "network_ms",
                            "worker_decode_ms",
                            "worker_queue_ms",
                            "model_ms",
                            "worker_overhead_ms",
                            "client_decode_ms",
                            "stage_sum_ms",
                            "stage_residual_ms",
                            "outer_overhead_ms",
                            "trace_id",
                            "error",
                        )
                    )
                    while time.monotonic() < deadline:
                        call_started = time.monotonic()
                        try:
                            images = {role: camera.read()[0] for role, camera in cameras.items()}
                            result = host.act(images, state, instruction=args.instruction, noise_seed=args.noise_seed)
                            elapsed_ms = (time.monotonic() - call_started) * 1000.0
                            telemetry = result.get("telemetry") or {}
                            server_latency = telemetry.get("server_infer_ms")

                            def to_ms(key, _tel=telemetry):
                                return float(_tel.get(key, 0)) / 1000.0

                            encode = to_ms("encode_us")
                            network = to_ms("net_wire_us")
                            worker_decode = to_ms("decode_us")
                            worker_queue = to_ms("queue_us")
                            model = to_ms("accel_exec_us")
                            session_total = to_ms("total_rtt_us")
                            worker_wall_us = int(telemetry.get("worker_wall_us", 0) or 0)
                            worker_overhead = (
                                max(0.0, worker_wall_us / 1000.0 - worker_decode - worker_queue - model)
                                if worker_wall_us
                                else 0.0
                            )
                            worker_total = (
                                worker_wall_us / 1000.0 if worker_wall_us else (worker_decode + worker_queue + model)
                            )
                            client_decode = max(0.0, session_total - encode - network - worker_total)
                            stage_sum = (
                                encode
                                + network
                                + worker_decode
                                + worker_queue
                                + model
                                + worker_overhead
                                + client_decode
                            )
                            stage_residual = session_total - stage_sum
                            outer_overhead = elapsed_ms - session_total
                            calls += 1
                            latencies_ms.append(elapsed_ms)
                            session_ms.append(session_total)
                            outer_overhead_ms.append(outer_overhead)
                            row_stages = {
                                "encode_ms": encode,
                                "network_ms": network,
                                "worker_decode_ms": worker_decode,
                                "worker_queue_ms": worker_queue,
                                "model_ms": model,
                                "worker_overhead_ms": worker_overhead,
                                "client_decode_ms": client_decode,
                                "stage_sum_ms": stage_sum,
                                "stage_residual_ms": stage_residual,
                            }
                            for name, value in row_stages.items():
                                stage_values[name].append(value)
                            if isinstance(server_latency, (int, float)) and math.isfinite(server_latency):
                                server_ms.append(float(server_latency))
                            writer.writerow(
                                (
                                    calls,
                                    time.monotonic() - started_at,
                                    "ok",
                                    f"{elapsed_ms:.3f}",
                                    f"{session_total:.3f}",
                                    f"{encode:.3f}",
                                    f"{network:.3f}",
                                    f"{worker_decode:.3f}",
                                    f"{worker_queue:.3f}",
                                    f"{model:.3f}",
                                    f"{worker_overhead:.3f}",
                                    f"{client_decode:.3f}",
                                    f"{stage_sum:.3f}",
                                    f"{stage_residual:.3f}",
                                    f"{outer_overhead:.3f}",
                                    telemetry.get("trace_id", ""),
                                    "",
                                )
                            )
                            metrics_file.flush()
                            if recording is not None:
                                recording.set_time("elapsed", duration=time.monotonic() - recording_start)
                                recording.log("/soak/client_latency_ms", rr.Scalars(elapsed_ms))
                                if isinstance(server_latency, (int, float)) and math.isfinite(server_latency):
                                    recording.log("/soak/server_infer_ms", rr.Scalars(float(server_latency)))
                        except Exception as exc:  # noqa: BLE001 -- count and continue the soak
                            errors += 1
                            if "camera" in str(exc).lower() or "frame" in str(exc).lower():
                                camera_errors += 1
                            writer.writerow(
                                (
                                    calls + errors,
                                    time.monotonic() - started_at,
                                    "error",
                                    *([""] * 12),
                                    "",
                                    f"{type(exc).__name__}: {exc}",
                                )
                            )
                            metrics_file.flush()
                            print(f"[soak] Request/capture error #{errors}: {type(exc).__name__}: {exc}", flush=True)
                            time.sleep(1.0)

                        now = time.monotonic()
                        if now - last_report >= 60.0:
                            recent = latencies_ms[-100:]
                            p50 = float(np.percentile(recent, 50)) if recent else float("nan")
                            p95 = float(np.percentile(recent, 95)) if recent else float("nan")
                            print(
                                f"[soak] elapsed={(now - started_at) / 3600:.2f}h calls={calls} errors={errors} "
                                f"recent_client_ms_p50={p50:.0f} p95={p95:.0f}",
                                flush=True,
                            )
                            last_report = now
            except KeyboardInterrupt:
                interrupted = True
                print("[soak] Interrupted; closing cameras and finalizing artifacts.", flush=True)
            finally:
                for camera in cameras.values():
                    camera.close()
    finally:
        if recording is not None:
            recording.disconnect()

    elapsed_sec = time.monotonic() - (soak_started_at or recording_start)

    def stats(values):
        if not values:
            return {
                "count": 0,
                "mean_ms": None,
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
                "max_ms": None,
            }
        return {
            "count": len(values),
            "mean_ms": float(np.mean(values)),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99)),
            "max_ms": float(np.max(values)),
        }

    summary = {
        "deployment": args.deployment,
        "model_family": args.policy_family,
        "requested_hours": args.soak_hours,
        "elapsed_sec": elapsed_sec,
        "predictions_ok": calls,
        "request_or_capture_errors": errors,
        "camera_errors": camera_errors,
        "interrupted": interrupted,
        "client_latency": stats(latencies_ms),
        "session_latency": stats(session_ms),
        "outer_overhead": stats(outer_overhead_ms),
        "per_request_stage_latency": {name: stats(values) for name, values in stage_values.items()},
        "server_infer_latency": stats(server_ms),
        "camera_frames": frame_counts if recording is not None else None,
        "rrd": str(output_path) if output_path is not None else None,
        "metrics_csv": str(metrics_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[soak] Complete: {calls} predictions, {errors} errors in {elapsed_sec / 3600:.2f} h. "
        f"Summary: {summary_path}",
        flush=True,
    )
