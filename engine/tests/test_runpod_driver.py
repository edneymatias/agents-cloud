"""Unit tests for RunPodDriver (REST API v2, 0600 key storage, GPU catalog)."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine.providers import DRIVERS, get_driver
from engine.providers.base import DriverError
from engine.providers.runpod import RunPodDriver, key_file_path


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


class RunPodDriverTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(
            os.environ,
            {
                "XDG_CONFIG_HOME": self._tmp.name,
                "RUNPOD_API_KEY": "",
            },
            clear=False,
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        self._tmp.cleanup()

    def test_registered_in_drivers(self) -> None:
        self.assertIn("runpod", DRIVERS)
        drv = get_driver("runpod")
        self.assertIsInstance(drv, RunPodDriver)
        self.assertEqual(drv.is_available(), (True, ""))
        self.assertFalse(drv.is_authenticated())

    def test_login_validates_v2_account_and_saves_key_0600(self) -> None:
        drv = RunPodDriver()
        fake = _FakeResponse({"id": "usr_123", "email": "dev@example.com"})
        with mock.patch("urllib.request.urlopen", return_value=fake) as m_open:
            drv.login(api_key="rpa_test_secret_key")

        req = m_open.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.runpod.io/v2/account")
        self.assertEqual(req.get_header("Authorization"), "Bearer rpa_test_secret_key")

        kpath = key_file_path()
        self.assertTrue(kpath.is_file())
        mode = stat.S_IMODE(kpath.stat().st_mode)
        self.assertEqual(mode, 0o600)
        self.assertTrue(drv.is_authenticated())

    def test_usage_parses_v2_balance_and_active_pods(self) -> None:
        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")

        def fake_urlopen(req, timeout=20):
            if req.full_url.endswith("/v2/billing/balance"):
                return _FakeResponse({"balanceAmount": 14.75, "billingMode": "PREPAID"})
            if req.full_url.endswith("/v2/pods"):
                return _FakeResponse(
                    {
                        "pods": [
                            {
                                "id": "pod_1",
                                "name": "omarchy-inkling",
                                "status": "RUNNING",
                                "cost": 0.69,
                                "gpu": {"type": "NVIDIA L40S"},
                            },
                            {
                                "id": "pod_2",
                                "name": "old-stopped",
                                "status": "EXITED",
                                "cost": 0.0,
                                "gpu": {"type": "NVIDIA L4"},
                            },
                        ]
                    }
                )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            snap = drv.usage()

        self.assertTrue(snap.authenticated)
        self.assertEqual(snap.unit, "USD")
        self.assertAlmostEqual(snap.remaining or 0.0, 14.75)
        self.assertAlmostEqual(snap.burn_rate_per_hour or 0.0, 0.69)
        self.assertEqual(len(snap.active_sessions), 1)
        self.assertEqual(snap.active_sessions[0]["gpu"], "NVIDIA L40S")

    def test_list_gpus_and_check_availability(self) -> None:
        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        fake = _FakeResponse(
            {
                "gpus": [
                    {
                        "id": "NVIDIA L4",
                        "name": "L4",
                        "manufacturer": "NVIDIA",
                        "memory": 24,
                        "secure": True,
                        "community": True,
                        "price": {"secure": 0.43, "community": 0.39},
                        "availability": "HIGH",
                        "minVcpuCount": 8,
                        "minRam": 32,
                    },
                    {
                        "id": "NVIDIA GeForce RTX 4090",
                        "name": "RTX 4090",
                        "manufacturer": "NVIDIA",
                        "memory": 24,
                        "secure": True,
                        "community": True,
                        "price": {"secure": 0.59, "community": 0.34},
                        "availability": "NONE",
                    },
                ]
            }
        )
        with mock.patch("urllib.request.urlopen", return_value=fake):
            gpus = drv.list_gpus()
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["display_name"], "RTX 4090")
        self.assertEqual(gpus[1]["display_name"], "L4")

        with mock.patch("urllib.request.urlopen", return_value=fake):
            self.assertTrue(drv.check_availability("L4"))
        with mock.patch("urllib.request.urlopen", return_value=fake):
            self.assertFalse(drv.check_availability("RTX 4090"))

    def test_missing_account_id_raises_driver_error(self) -> None:
        drv = RunPodDriver()
        fake = _FakeResponse({})
        with mock.patch("urllib.request.urlopen", return_value=fake):
            with self.assertRaises(DriverError):
                drv.login(api_key="bad_key")

    def test_provision_community_fallback_to_secure_and_never_sends_api_key(self) -> None:
        import io
        import urllib.error

        drv = RunPodDriver()
        drv._save_api_key("rpa_super_secret")
        drv.log_dir = Path(self._tmp.name) / "logs"

        post_bodies: list[dict] = []

        def fake_urlopen(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse(
                    {
                        "gpus": [
                            {
                                "id": "NVIDIA A40",
                                "name": "A40",
                                "memory": 48,
                                "secure": True,
                                "community": True,
                                "price": {"secure": 0.59, "community": 0.35},
                                "availability": "MEDIUM",
                            }
                        ]
                    }
                )
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                body = json.loads(req.data.decode("utf-8"))
                post_bodies.append(body)
                if body["cloud"] == "COMMUNITY":
                    raise urllib.error.HTTPError(
                        req.full_url,
                        400,
                        "Bad Request",
                        {},
                        io.BytesIO(b'{"message": "No available instances"}'),
                    )
                return _FakeResponse({"id": "pod_abc123", "status": "PROVISIONING"})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_abc123" and req.get_method() == "GET":
                return _FakeResponse(
                    {
                        "id": "pod_abc123",
                        "status": "RUNNING",
                        "ssh": {"direct": {"host": "194.68.245.10", "port": 22045, "username": "root"}},
                    }
                )
            raise AssertionError(f"Unexpected request: {req.get_method()} {req.full_url}")

        class _DummySock:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 AAAATEST omarchy")),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
            mock.patch("socket.create_connection", return_value=_DummySock()),
        ):
            session = drv.provision("A40", "inkling-2-mini-runpod")

        self.assertEqual(len(post_bodies), 2)
        self.assertEqual([b["cloud"] for b in post_bodies], ["COMMUNITY", "SECURE"])
        for body in post_bodies:
            self.assertEqual(body["gpu"], {"id": "NVIDIA A40", "count": 1})
            self.assertIn("PUBLIC_KEY", body["env"])
            self.assertNotIn("RUNPOD_API_KEY", body["env"])
            self.assertNotIn("rpa_super_secret", json.dumps(body))
        self.assertEqual(session.session_id, "pod_abc123")
        self.assertEqual(session.meta["ssh_host"], "194.68.245.10")
        self.assertEqual(session.meta["ssh_port"], 22045)
        self.assertEqual(session.meta["cloud"], "SECURE")
        self.assertAlmostEqual(session.meta["cost_rate"], 0.59)

    def test_provision_partial_failure_cleans_up_pod_and_marks_uncertain_on_stop_error(self) -> None:
        import io
        import urllib.error

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"

        delete_calls: list[str] = []

        def fake_urlopen(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse({"gpus": []})
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                return _FakeResponse({"id": "pod_leak_test"})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_leak_test" and req.get_method() == "GET":
                return _FakeResponse({"id": "pod_leak_test", "status": "ERROR"})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_leak_test" and req.get_method() == "DELETE":
                delete_calls.append(req.full_url)
                raise urllib.error.HTTPError(
                    req.full_url, 500, "Server Error", {}, io.BytesIO(b'{"message": "boom"}')
                )
            raise AssertionError(f"Unexpected request: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 AAAATEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("NVIDIA A40", "inkling-2-mini-runpod")

        self.assertEqual(len(delete_calls), 1)
        self.assertEqual(getattr(ctx.exception, "uncertain_session_id", None), "pod_leak_test")

    def test_bootstrap_sets_workspace_work_dir_and_retries_ssh_255(self) -> None:
        from engine.providers.base import SessionHandle

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"
        key_path = Path(self._tmp.name) / "id_ed25519"
        session = SessionHandle(
            provider="runpod",
            session_id="pod_boot",
            gpu="A40",
            recipe_id="inkling-2-mini-runpod",
            remote_port=0,
            local_port=0,
            started_ms=0,
            log_path=str(drv.log_dir / "inkling-2-mini-runpod.log"),
            meta={"ssh_host": "194.68.245.10", "ssh_port": 22045, "ssh_user": "root"},
        )
        captured: list[tuple[list[str], str]] = []
        results = [mock.Mock(returncode=255), mock.Mock(returncode=0)]

        def fake_run(cmd, input="", **kwargs):
            captured.append((list(cmd), input))
            return results.pop(0)

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(key_path, "ssh-ed25519 AAAATEST")),
            mock.patch("subprocess.run", side_effect=fake_run),
            mock.patch("time.sleep"),
        ):
            drv.bootstrap(
                session,
                runtime={"id": "tensorfold-x86-cuda", "port": 18100, "bootstrap_script": "echo ok"},
                recipe={"artifacts": [], "server": {"args": ["--ctx", "131072"]}},
                api_key="local_tok_123",
            )

        self.assertEqual(len(captured), 2)
        cmd, script = captured[0]
        self.assertIn("IdentitiesOnly=yes", cmd)
        self.assertIn("BatchMode=yes", cmd)
        self.assertTrue(any("known_hosts" in a for a in cmd))
        self.assertIn("export OMARCHY_CLOUD_WORK_DIR=/workspace/omarchy-cloud", script)
        self.assertNotIn("rpa_valid", script)

    def test_open_tunnel_uses_dedicated_key_and_loopback_forward(self) -> None:
        from engine.providers.base import SessionHandle

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"
        key_path = Path(self._tmp.name) / "omarchy" / "cloud-models" / "id_ed25519"
        session = SessionHandle(
            provider="runpod",
            session_id="pod_tun",
            gpu="A40",
            recipe_id="inkling-2-mini-runpod",
            remote_port=18100,
            local_port=0,
            started_ms=0,
            log_path=str(drv.log_dir / "inkling-2-mini-runpod.log"),
            meta={"ssh_host": "194.68.245.10", "ssh_port": 22045, "ssh_user": "root"},
        )
        fake_proc = mock.Mock(pid=42424)
        fake_proc.poll.return_value = None

        class _DummySock:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(key_path, "ssh-ed25519 AAAATEST")),
            mock.patch("subprocess.Popen", return_value=fake_proc) as m_popen,
            mock.patch("socket.create_connection", return_value=_DummySock()),
        ):
            tun = drv.open_tunnel(session, remote_port=18100, local_port=18199)

        argv = m_popen.call_args.args[0]
        self.assertEqual(tun.pid, 42424)
        self.assertIn("127.0.0.1:18199:127.0.0.1:18100", argv)
        self.assertIn("IdentitiesOnly=yes", argv)
        self.assertIn(str(key_path), argv)

    def test_stop_confirmed_on_2xx_and_404_raises_on_500(self) -> None:
        import io
        import urllib.error

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")

        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse({})) as m_open:
            drv.stop("pod_ok")
        self.assertEqual(m_open.call_args.args[0].get_method(), "DELETE")

        err_404 = urllib.error.HTTPError("https://api.runpod.io/v2/pods/pod_gone", 404, "Not Found", {}, io.BytesIO(b""))
        with mock.patch("urllib.request.urlopen", side_effect=err_404):
            drv.stop("pod_gone")

        err_500 = urllib.error.HTTPError("https://api.runpod.io/v2/pods/pod_err", 500, "Server Error", {}, io.BytesIO(b"fail"))
        with mock.patch("urllib.request.urlopen", side_effect=err_500):
            with self.assertRaises(DriverError):
                drv.stop("pod_err")


if __name__ == "__main__":
    unittest.main()
