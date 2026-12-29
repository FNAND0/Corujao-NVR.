import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from server import main


class NvrApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.database_path = root / "nvr.sqlite3"
        self.recordings_path = root / "recordings"
        self.patchers = [
            patch.object(main, "DB_PATH", self.database_path),
            patch.object(main, "RECORDINGS_DIR", self.recordings_path),
            patch.object(main, "ensure_relay_streams", new_callable=AsyncMock),
            patch.object(main, "configure_stream", new_callable=AsyncMock, return_value=(True, None)),
            patch.object(main, "check_camera_tcp", new_callable=AsyncMock, return_value=True),
            patch.object(main, "test_rtsp", new_callable=AsyncMock, return_value={
                "ok": True, "code": "connected", "message": "Vídeo confirmado.", "tcp_ok": True
            }),
            patch.object(main, "relay_request", new_callable=AsyncMock, return_value=SimpleNamespace(
                json=lambda: {"sala": {"producers": [{"status": "online"}]}}
            )),
        ]
        for item in self.patchers:
            item.start()
        self.client_context = TestClient(main.app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        for item in reversed(self.patchers):
            item.stop()
        self.temporary_directory.cleanup()

    def test_browser_security_headers_are_applied_and_api_is_not_cached(self):
        frontend = self.client.get("/")
        self.assertEqual(frontend.headers["x-content-type-options"], "nosniff")
        self.assertEqual(frontend.headers["x-frame-options"], "DENY")
        self.assertIn("frame-ancestors 'none'", frontend.headers["content-security-policy"])

        api_response = self.client.get("/api/cameras")
        self.assertEqual(api_response.headers["cache-control"], "no-store")

    def test_camera_credentials_are_not_returned_and_blank_password_preserves_saved_secret(self):
        response = self.client.get("/api/cameras")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["name"], "Sala")
        self.assertNotIn("password", response.json()[0])
        self.assertNotIn("username", response.json()[0])

        payload = {
            "name": "Escritório",
            "ip": "192.168.0.20",
            "port": 554,
            "path": "/live/ch0",
            "username": "admin",
            "password": "local-secret",
        }
        created = self.client.post("/api/cameras", json=payload)
        self.assertEqual(created.status_code, 200)
        camera = created.json()
        self.assertNotIn("password", camera)
        self.assertNotIn("username", camera)
        self.assertNotIn("local-secret", created.text)
        self.assertEqual(main.find_camera(camera["id"])["password"], "local-secret")

        payload["password"] = ""
        updated = self.client.put(f"/api/cameras/{camera['id']}", json=payload)
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(main.find_camera(camera["id"])["username"], "admin")
        self.assertEqual(main.find_camera(camera["id"])["password"], "local-secret")

    def test_camera_test_returns_rtsp_diagnostic_without_persisting_camera(self):
        with patch.object(main, "test_rtsp", new_callable=AsyncMock, return_value={
            "ok": False,
            "code": "authentication_failed",
            "message": "Autenticação RTSP recusada.",
        }):
            response = self.client.post("/api/cameras/test", json={
                "name": "Sala",
                "ip": "192.168.0.2",
                "port": 554,
                "path": "/live/ch0",
                "username": "admin",
                "password": "incorrect",
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["code"], "authentication_failed")
        self.assertEqual(len(main.get_camera_rows()), 1)

    def test_recording_is_playable_and_timestamp_uses_manaus_offset(self):
        directory = self.recordings_path / "sala"
        directory.mkdir(parents=True)
        filename = "sala_20261208_010203.mp4"
        (directory / filename).write_bytes(b"mp4 test")

        with patch.object(main, "probe_recording_duration", new_callable=AsyncMock, return_value=299.5):
            response = self.client.get("/api/recordings")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["created_at"][-6:], "-04:00")
        self.assertEqual(response.json()[0]["duration_seconds"], 299.5)
        video = self.client.get(f"/api/recordings/{filename}")
        self.assertEqual(video.status_code, 200)
        self.assertEqual(video.headers["content-type"], "video/mp4")
        self.assertEqual(video.content, b"mp4 test")

    def test_rtsp_url_brackets_ipv6_host_once(self):
        url = main.rtsp_url({
            "ip": "fd00::2",
            "port": 554,
            "path": "/live/ch0",
            "username": "",
            "password": "",
        })
        self.assertEqual(url, "rtsp://[fd00::2]:554/live/ch0")

    def test_camera_status_transitions_create_single_offline_and_recovery_events(self):
        camera = main.get_camera_rows()[0]
        statuses = {}
        with patch.object(main, "check_camera_tcp", new_callable=AsyncMock, side_effect=[False, False, True]):
            asyncio.run(main.update_camera_statuses([camera], statuses))
            asyncio.run(main.update_camera_statuses([camera], statuses))
            asyncio.run(main.update_camera_statuses([camera], statuses))

        events = self.client.get("/api/events").json()
        self.assertEqual([event["kind"] for event in events], ["camera_online", "camera_offline"])

    def test_ffmpeg_start_failure_is_recorded_only_once(self):
        camera = main.get_camera_rows()[0]
        manager = main.RecordingManager()
        with patch.object(main.shutil, "which", return_value="ffmpeg"), patch(
            "server.main.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            side_effect=OSError("ffmpeg unavailable"),
        ):
            asyncio.run(manager._start(camera, ()))
            asyncio.run(manager._start(camera, ()))

        events = self.client.get("/api/events").json()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["kind"], "recording_error")


if __name__ == "__main__":
    unittest.main()
