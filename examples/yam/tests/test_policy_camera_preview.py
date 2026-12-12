"""Hardware-free checks for the camera-only policy-slot preflight."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import policy_camera_preview as preview
from fastapi.testclient import TestClient
from omegaconf import OmegaConf


class PolicyCameraPreviewTests(unittest.TestCase):
    def test_slot_mapping_matches_molmoact_input_order(self):
        """The human preview must not accidentally inherit YAML dict ordering."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "physical.yaml"
            OmegaConf.save(
                OmegaConf.create(
                    {
                        "sensors": {
                            "cameras": {
                                # Deliberately use a non-model order here.
                                "right_camera": {"device_id": "/dev/right"},
                                "front_camera": {"device_id": "/dev/front"},
                                "left_camera": {"device_id": "/dev/left"},
                            }
                        }
                    }
                ),
                config_path,
            )
            specs = preview.load_policy_camera_specs(config_path)

        self.assertEqual(
            [(spec.slot.model_key, spec.slot.config_key, spec.device) for spec in specs],
            [
                ("top_cam", "front_camera", "/dev/front"),
                ("left_cam", "left_camera", "/dev/left"),
                ("right_cam", "right_camera", "/dev/right"),
            ],
        )

    def test_disabled_camera_is_not_treated_as_a_valid_model_input(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "physical.yaml"
            OmegaConf.save(
                OmegaConf.create(
                    {
                        "sensors": {
                            "cameras": {
                                "front_camera": {"device_id": "/dev/front"},
                                "left_camera": {"device_id": "/dev/left", "enabled": False},
                                "right_camera": {"device_id": "/dev/right"},
                            }
                        }
                    }
                ),
                config_path,
            )
            with self.assertRaisesRegex(ValueError, "left_camera is disabled"):
                preview.load_policy_camera_specs(config_path)

    def test_white_table_coverage_is_diagnostic_only(self):
        image = np.full(preview.EXPECTED_SHAPE, 170, dtype=np.uint8)
        image[:288] = 255
        quality = preview.frame_quality(image)
        self.assertTrue(quality["technical_ready"])
        self.assertAlmostEqual(quality["clipped_white_fraction"], 0.8)

    def test_quality_uses_the_motor_enable_technical_contract(self):
        ready = np.full(preview.EXPECTED_SHAPE, 100, dtype=np.uint8)
        quality = preview.frame_quality(ready)
        self.assertTrue(quality["technical_ready"])
        self.assertEqual(quality["reason"], "ready")

        wrong_shape = preview.frame_quality(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(wrong_shape["technical_ready"])
        self.assertIn("expected uint8", str(wrong_shape["reason"]))

        overexposed = preview.frame_quality(np.full(preview.EXPECTED_SHAPE, 255, dtype=np.uint8))
        self.assertFalse(overexposed["technical_ready"])
        self.assertEqual(overexposed["reason"], "exposure outside preflight range")

    def test_load_overlay_dir_matches_aliases_subirs_and_resizes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            overlay_dir = Path(temp_dir)
            # Direct file by config_key, non-target resolution (should resize to 640x360).
            top_bgr = np.full((240, 320, 3), (20, 40, 200), dtype=np.uint8)
            cv2.imwrite(str(overlay_dir / "front_camera.png"), top_bgr)
            # Subdirectory by model_key with sorted frames.
            left_dir = overlay_dir / "left_cam"
            left_dir.mkdir()
            left_bgr = np.full((360, 640, 3), (30, 180, 30), dtype=np.uint8)
            cv2.imwrite(str(left_dir / "000000.jpg"), left_bgr)
            # Direct file by LeRobot observation key.
            right_bgr = np.full((360, 640, 3), (200, 50, 20), dtype=np.uint8)
            cv2.imwrite(str(overlay_dir / "observation.images.right.png"), right_bgr)

            overlays = preview.load_overlay_dir(overlay_dir)

        self.assertEqual(set(overlays.keys()), {"top_cam", "left_cam", "right_cam"})
        for jpeg_bytes in overlays.values():
            decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape, preview.EXPECTED_SHAPE)

    def test_load_overlay_dir_errors_when_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            empty_dir = Path(temp_dir)
            with self.assertRaisesRegex(ValueError, "No matching camera reference images"):
                preview.load_overlay_dir(empty_dir)
            with self.assertRaisesRegex(ValueError, "does not exist"):
                preview.load_overlay_dir(empty_dir / "missing")

    def test_load_overlay_dataset_lerobot_v2_and_v3(self):
        def _write_test_mp4(path: Path, frames_bgr: list[np.ndarray]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frames_bgr[0].shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
            self.assertTrue(writer.isOpened())
            try:
                for frame in frames_bgr:
                    writer.write(frame)
            finally:
                writer.release()

        with tempfile.TemporaryDirectory() as temp_dir:
            v2_dir = Path(temp_dir) / "lerobot_v2"
            frame0 = np.full((360, 640, 3), (10, 20, 220), dtype=np.uint8)
            frame1 = np.full((360, 640, 3), (220, 20, 10), dtype=np.uint8)
            _write_test_mp4(
                v2_dir / "videos" / "chunk-000" / "observation.images.middle" / "episode_000001.mp4",
                [frame0, frame1],
            )
            _write_test_mp4(
                v2_dir / "videos" / "chunk-000" / "observation.images.left" / "episode_000001.mp4",
                [frame0, frame1],
            )
            overlays_v2 = preview.load_overlay_dataset(v2_dir, episode=1, frame_idx=1)

            self.assertEqual(set(overlays_v2.keys()), {"top_cam", "left_cam"})
            decoded_top = cv2.imdecode(np.frombuffer(overlays_v2["top_cam"], dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded_top)
            # Frame 1 is predominantly blue (BGR ~ [220, 20, 10]).
            self.assertGreater(float(decoded_top[..., 0].mean()), float(decoded_top[..., 2].mean()))

            v3_dir = Path(temp_dir) / "lerobot_v3"
            _write_test_mp4(
                v3_dir / "videos" / "observation.images.right_wrist" / "chunk-000" / "file-000.mp4",
                [frame0],
            )
            overlays_v3 = preview.load_overlay_dataset(v3_dir, episode=0, frame_idx=0)
            self.assertEqual(set(overlays_v3.keys()), {"right_cam"})

    def test_app_serves_overlay_endpoints_and_slider_ui(self):
        specs = tuple(
            preview.CameraSpec(slot=slot, device=f"/dev/{slot.config_key}")
            for slot in preview.POLICY_CAMERA_SLOTS
        )
        ok, encoded = cv2.imencode(".jpg", np.full((360, 640, 3), 120, dtype=np.uint8))
        self.assertTrue(ok)
        overlay_bytes = bytes(encoded)

        with_overlay = preview.PolicyCameraPreview(
            specs,
            fps=5.0,
            jpeg_quality=80,
            overlay_jpegs={"top_cam": overlay_bytes},
            overlay_alpha=0.5,
        )
        client = TestClient(preview.make_app(with_overlay))

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn('id="overlay-alpha"', home.text)
        self.assertIn("Live (0%)", home.text)
        self.assertIn("50%", home.text)
        self.assertIn("Ref (100%)", home.text)
        self.assertIn('src="/overlay/top_cam.jpg"', home.text)
        self.assertNotIn('src="/overlay/left_cam.jpg"', home.text)

        top_resp = client.get("/overlay/top_cam.jpg")
        self.assertEqual(top_resp.status_code, 200)
        self.assertEqual(top_resp.headers["content-type"], "image/jpeg")
        self.assertEqual(top_resp.content, overlay_bytes)

        self.assertEqual(client.get("/overlay/left_cam.jpg").status_code, 404)
        self.assertEqual(client.get("/overlay/unknown_cam.jpg").status_code, 404)

        status_resp = client.get("/status")
        self.assertEqual(status_resp.status_code, 200)
        status_json = status_resp.json()
        self.assertTrue(status_json["top_cam"]["has_overlay"])
        self.assertFalse(status_json["left_cam"]["has_overlay"])

        without_overlay = preview.PolicyCameraPreview(specs, fps=5.0, jpeg_quality=80)
        no_overlay_home = TestClient(preview.make_app(without_overlay)).get("/")
        self.assertEqual(no_overlay_home.status_code, 200)
        self.assertNotIn('id="overlay-alpha"', no_overlay_home.text)

    def test_cli_overlay_argument_validation(self):
        with self.assertRaisesRegex(SystemExit, "at most one of --overlay-dir or --overlay-dataset"):
            preview.main(["--overlay-dir", "a", "--overlay-dataset", "b"])
        with self.assertRaisesRegex(SystemExit, "--overlay-alpha must be in"):
            preview.main(["--overlay-alpha", "1.5"])
        with self.assertRaisesRegex(SystemExit, "--overlay-episode must be non-negative"):
            preview.main(["--overlay-episode", "-1"])
        with self.assertRaisesRegex(SystemExit, "--overlay-frame must be non-negative"):
            preview.main(["--overlay-frame", "-1"])


if __name__ == "__main__":
    unittest.main()
