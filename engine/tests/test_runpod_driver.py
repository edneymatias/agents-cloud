"""Unit tests for RunPodDriver (REST API v2, 0600 key storage, GPU catalog)."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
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
                        io.BytesIO(
                            b'{"detail":"There are no longer any instances available with the requested specifications. Please refresh and try again.","status":400,"title":"Bad Request"}'
                        ),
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
        self.assertIn("export OMARCHY_CLOUD_IDLE_STOP_SECONDS=900", script)
        self.assertIn("ClientAliveInterval 15", script)
        self.assertIn("ClientAliveCountMax 4", script)
        self.assertIn("/workspace/omarchy-cloud/remote-watchdog.sh", script)
        self.assertIn("runpodctl remove pod", script)
        self.assertIn("^sshd(-session)?:[[:space:]]+[a-zA-Z0-9._-]+(@(notty|pts)|[[:space:]]*$)", script)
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

    def test_provision_capacity_vs_permanent_errors_and_unknown_gpu(self) -> None:
        import io
        import urllib.error

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"

        catalog = {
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

        # 1. Unknown GPU fails before any POST /v2/pods.
        posts: list[dict] = []

        def fake_unknown(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse(catalog)
            if req.get_method() == "POST":
                posts.append(json.loads(req.data.decode("utf-8")))
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_unknown),
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("NVIDIA NonExistent 9999", "inkling-2-mini-runpod")
        self.assertFalse(ctx.exception.capacity)
        self.assertEqual(posts, [])

        # 2. HTTP 400 "Insufficient balance" fails immediately with capacity=False (never falls back to SECURE).
        posts.clear()

        def fake_low_balance(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse(catalog)
            if req.get_method() == "POST":
                posts.append(json.loads(req.data.decode("utf-8")))
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(b'{"detail": "Insufficient balance to create pod"}'),
                )
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_low_balance),
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod")
        self.assertFalse(ctx.exception.capacity)
        self.assertIn("Insufficient balance", str(ctx.exception))
        self.assertEqual(len(posts), 1)

        # 3. Real RunPod v2 out-of-stock HTTP 400 on both tiers raises capacity=True.
        posts.clear()

        def fake_real_oos(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse(catalog)
            if req.get_method() == "POST":
                posts.append(json.loads(req.data.decode("utf-8")))
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(
                        b'{"detail":"There are no longer any instances available with the requested specifications. Please refresh and try again.","status":400,"title":"Bad Request"}'
                    ),
                )
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_real_oos),
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod")
        self.assertTrue(ctx.exception.capacity)
        self.assertEqual([p["cloud"] for p in posts], ["COMMUNITY", "SECURE"])

    def test_ambiguous_create_reconciles_by_name_and_never_duplicates(self) -> None:
        import urllib.error

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"

        catalog = {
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

        class _DummySock:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        # Case A2: POST times out, first GET /v2/pods is empty, second GET finds the created pod -> adopts it!
        post_names: list[str] = []
        list_calls = [0]

        def fake_adopt_second_poll(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse(catalog)
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                post_names.append(json.loads(req.data.decode("utf-8"))["name"])
                raise urllib.error.URLError("timed out")
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "GET":
                list_calls[0] += 1
                if list_calls[0] == 1:
                    return _FakeResponse({"pods": []})
                return _FakeResponse({"pods": [{"id": "pod_adopted_1", "name": post_names[0], "status": "RUNNING"}]})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_adopted_1":
                return _FakeResponse(
                    {
                        "id": "pod_adopted_1",
                        "status": "RUNNING",
                        "ssh": {"direct": {"host": "194.68.245.10", "port": 22045, "username": "root"}},
                    }
                )
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_adopt_second_poll),
            mock.patch("socket.create_connection", return_value=_DummySock()),
            mock.patch("engine.providers.runpod.time.sleep"),
        ):
            session = drv.provision("A40", "inkling-2-mini-runpod")

        self.assertEqual(len(post_names), 1)
        self.assertEqual(list_calls[0], 2)
        self.assertEqual(session.session_id, "pod_adopted_1")

        # Case B: POST times out and GET never finds the pod within window -> capacity=False + pod_name in error, zero 2nd POST.
        post_names.clear()
        fake_now = [0.0]

        def fake_clock() -> float:
            return fake_now[0]

        def fake_sleep(sec: float) -> None:
            fake_now[0] += sec

        def fake_never_found(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse(catalog)
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                post_names.append(json.loads(req.data.decode("utf-8"))["name"])
                raise urllib.error.URLError("timed out")
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "GET":
                return _FakeResponse({"pods": []})
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_never_found),
            mock.patch("engine.providers.runpod.time.monotonic", side_effect=fake_clock),
            mock.patch("engine.providers.runpod.time.sleep", side_effect=fake_sleep),
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod")
        self.assertFalse(ctx.exception.capacity)
        self.assertEqual(len(post_names), 1)
        self.assertIn(post_names[0], str(ctx.exception))
        self.assertEqual(ctx.exception.uncertain_session_id, f"name:{post_names[0]}")

        # Case D: POST returns 200 without "id" -> reconciles without posting to next tier.
        post_names.clear()
        fake_now[0] = 0.0

        def fake_200_no_id(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse(catalog)
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                post_names.append(json.loads(req.data.decode("utf-8"))["name"])
                return _FakeResponse({"status": "PROVISIONING"})
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "GET":
                raise urllib.error.URLError("network down")
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_200_no_id),
            mock.patch("engine.providers.runpod.time.monotonic", side_effect=fake_clock),
            mock.patch("engine.providers.runpod.time.sleep", side_effect=fake_sleep),
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod")
        self.assertFalse(ctx.exception.capacity)
        self.assertEqual(len(post_names), 1)

    def test_provision_cancel_during_poll_deletes_pod_and_marks_cancelled(self) -> None:
        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"

        deleted: list[str] = []
        polls = [0]
        cancelled = [False]

        def fake_urlopen(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse({"gpus": []})
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                return _FakeResponse({"id": "pod_cancel_me"})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_cancel_me" and req.get_method() == "GET":
                polls[0] += 1
                cancelled[0] = True
                return _FakeResponse({"id": "pod_cancel_me", "status": "RUNNING", "ssh": {"direct": None}})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_cancel_me" and req.get_method() == "DELETE":
                deleted.append(req.full_url)
                return _FakeResponse({})
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
            mock.patch("engine.providers.runpod.time.sleep"),
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod", should_cancel=lambda: cancelled[0])

        self.assertTrue(ctx.exception.cancelled)
        self.assertFalse(ctx.exception.capacity)
        self.assertIsNone(ctx.exception.uncertain_session_id)
        self.assertEqual(len(deleted), 1)

    def test_missing_availability_returns_none_and_cache_marks_available(self) -> None:
        from engine.state import load_provider_gpu_cache, save_provider_gpu_cache

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        fake = _FakeResponse(
            {
                "gpus": [
                    {
                        "id": "NVIDIA A40",
                        "name": "A40",
                        "memory": 48,
                        "secure": True,
                        "community": True,
                        "price": {"secure": 0.59, "community": 0.35},
                        "availability": "",
                    }
                ]
            }
        )
        with mock.patch("urllib.request.urlopen", return_value=fake):
            self.assertIsNone(drv.check_availability("A40"))
        with mock.patch("urllib.request.urlopen", return_value=fake):
            self.assertIsNone(drv.check_availability("Unknown GPU"))

        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": self._tmp.name}, clear=False):
            save_provider_gpu_cache(
                "runpod",
                [
                    {
                        "id": "NVIDIA A40",
                        "display_name": "A40",
                        "community_cloud": True,
                        "secure_cloud": True,
                        "community_price": 0.35,
                        "secure_price": 0.59,
                        "stock_status": "",
                    }
                ],
            )
            cached = load_provider_gpu_cache("runpod")
        self.assertTrue(cached["a40"]["available"])

    def test_logout_clears_caches_and_collector_respects_missing_key(self) -> None:
        from engine import collector_runpod
        from engine.state import save_provider_gpu_cache

        env = {
            "XDG_CONFIG_HOME": os.path.join(self._tmp.name, "cfg"),
            "XDG_CACHE_HOME": os.path.join(self._tmp.name, "cache"),
            "XDG_STATE_HOME": os.path.join(self._tmp.name, "state"),
            "PI_CODING_AGENT_DIR": os.path.join(self._tmp.name, "pi-empty"),
            "RUNPOD_API_KEY": "",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            drv = RunPodDriver()
            drv._save_api_key("rpa_valid")

            def fake_urlopen(req, timeout=20):
                if req.full_url.endswith("/v2/billing/balance"):
                    return _FakeResponse({"balanceAmount": 15.0})
                if req.full_url.endswith("/v2/pods"):
                    return _FakeResponse({"pods": []})
                if "catalog/gpus" in req.full_url:
                    return _FakeResponse({"gpus": []})
                raise AssertionError(req.full_url)

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                rec = collector_runpod.collect_record(force=True, driver=drv)
            self.assertTrue(rec["ready"])
            self.assertEqual(rec["balance"]["remaining"], 15.0)
            save_provider_gpu_cache("runpod", [{"id": "NVIDIA A40", "display_name": "A40"}])

            # Delete key directly (without logout) -> collector must NOT serve stale fresh balance cache.
            key_file_path().unlink()
            rec_after_delete = collector_runpod.collect_record(force=False, driver=drv)
            self.assertFalse(rec_after_delete["ready"])
            self.assertNotIn("balance", rec_after_delete)

            # Re-save key + caches, then logout -> must remove key and both caches.
            drv._save_api_key("rpa_valid")
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                collector_runpod.collect_record(force=True, driver=drv)
            gpu_cache = save_provider_gpu_cache("runpod", [{"id": "NVIDIA A40", "display_name": "A40"}])
            self.assertTrue(collector_runpod._cache_path().is_file())
            self.assertTrue(gpu_cache.is_file())
            drv.logout()
            self.assertFalse(key_file_path().is_file())
            self.assertFalse(collector_runpod._cache_path().is_file())
            self.assertFalse(gpu_cache.is_file())

    def test_post_create_log_or_handoff_failure_never_loses_pod_id(self) -> None:
        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"

        def fake_urlopen(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse({"gpus": []})
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                return _FakeResponse({"id": "pod_handoff_1"})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_handoff_1" and req.get_method() == "GET":
                return _FakeResponse(
                    {
                        "id": "pod_handoff_1",
                        "status": "RUNNING",
                        "ssh": {"direct": {"host": "194.68.245.10", "port": 22045, "username": "root"}},
                    }
                )
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        class _DummySock:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        # 1. Log write raising OSError after creation must NOT abort provisioning or leak the pod.
        orig_open = Path.open

        def failing_log_open(path_self, *a, **kw):
            if str(path_self).endswith(".log"):
                raise OSError("No space left on device")
            return orig_open(path_self, *a, **kw)

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
            mock.patch("socket.create_connection", return_value=_DummySock()),
            mock.patch.object(Path, "open", failing_log_open),
        ):
            session = drv.provision("A40", "inkling-2-mini-runpod")
        self.assertEqual(session.session_id, "pod_handoff_1")

        # 2. Failure in _clear_known_host (post-TCP handoff) must invoke stop(pod_id) and mark uncertain_session_id if stop fails.
        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
            mock.patch("socket.create_connection", return_value=_DummySock()),
            mock.patch.object(drv, "_clear_known_host", side_effect=RuntimeError("ssh-keygen boom")),
            mock.patch.object(drv, "stop", side_effect=DriverError("offline")) as m_stop,
        ):
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod")
        m_stop.assert_called_once_with("pod_handoff_1")
        self.assertEqual(ctx.exception.uncertain_session_id, "pod_handoff_1")
        self.assertFalse(ctx.exception.capacity)

    def test_ambiguous_create_reconciles_despite_cancel_and_stop_resolves_name_token(self) -> None:
        import urllib.error

        drv = RunPodDriver()
        drv._save_api_key("rpa_valid")
        drv.log_dir = Path(self._tmp.name) / "logs"

        # 1. Cancel is already True during reconciliation, 1st GET is empty, 2nd GET finds late pod -> MUST keep polling and DELETE it!
        post_names: list[str] = []
        list_calls = [0]
        deleted: list[str] = []
        fake_now = [0.0]

        def fake_clock() -> float:
            return fake_now[0]

        def fake_sleep(sec: float) -> None:
            fake_now[0] += sec

        def fake_cancel_then_late_pod(req, timeout=20):
            if req.full_url.startswith("https://api.runpod.io/v2/catalog/gpus"):
                return _FakeResponse({"gpus": []})
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST":
                post_names.append(json.loads(req.data.decode("utf-8"))["name"])
                raise urllib.error.URLError("timed out")
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "GET":
                list_calls[0] += 1
                if list_calls[0] == 1:
                    return _FakeResponse({"pods": []})
                return _FakeResponse({"pods": [{"id": "pod_late_cancel", "name": post_names[0], "status": "RUNNING"}]})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_late_cancel" and req.get_method() == "DELETE":
                deleted.append(req.full_url)
                return _FakeResponse({})
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        cancel_armed = [False]

        def should_cancel_after_post() -> bool:
            return bool(post_names) and cancel_armed[0]

        with (
            mock.patch.dict(os.environ, {"XDG_STATE_HOME": self._tmp.name}, clear=False),
            mock.patch.object(drv, "ensure_ssh_key", return_value=(Path(self._tmp.name) / "id_ed25519", "ssh-ed25519 TEST")),
            mock.patch("urllib.request.urlopen", side_effect=fake_cancel_then_late_pod),
            mock.patch("engine.providers.runpod.time.monotonic", side_effect=fake_clock),
            mock.patch("engine.providers.runpod.time.sleep", side_effect=fake_sleep),
        ):
            cancel_armed[0] = True
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod", should_cancel=should_cancel_after_post)

        self.assertEqual(list_calls[0], 2)
        self.assertEqual(len(deleted), 1)
        self.assertTrue(ctx.exception.cancelled)
        self.assertFalse(ctx.exception.capacity)
        self.assertIsNone(ctx.exception.uncertain_session_id)

        # 2. stop("name:<pod_name>") finds and deletes a late-appearing pod.
        deleted.clear()
        late_name = "omarchy-inkling-2-mini-runpod-1700000000-abc123"

        def fake_stop_by_name(req, timeout=20):
            if req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "GET":
                return _FakeResponse({"pods": [{"id": "pod_very_late", "name": late_name, "status": "RUNNING"}]})
            if req.full_url == "https://api.runpod.io/v2/pods/pod_very_late" and req.get_method() == "DELETE":
                deleted.append(req.full_url)
                return _FakeResponse({})
            raise AssertionError(f"Unexpected call: {req.get_method()} {req.full_url}")

        with mock.patch("urllib.request.urlopen", side_effect=fake_stop_by_name):
            drv.stop(f"name:{late_name}")
        self.assertEqual(len(deleted), 1)

        # 3. Empty GET /v2/pods for name:<pod_name> NEVER clears on its own (even long after creation window).
        now_ts = int(time.time())
        old_name = f"omarchy-inkling-2-mini-runpod-{now_ts - 3600}-def456"

        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse({"pods": []})):
            with self.assertRaises(DriverError) as ctx:
                drv.stop(f"name:{old_name}")
        self.assertTrue(getattr(ctx.exception, "uncertain_not_found", False))
        self.assertIn("--confirm-clear", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
