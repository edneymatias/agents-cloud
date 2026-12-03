"""Unit tests for RunPodDriver (REST API v2, 0600 key storage, GPU catalog)."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
