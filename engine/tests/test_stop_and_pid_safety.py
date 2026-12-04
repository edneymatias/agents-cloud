"""Regression tests for confirmed remote stop and PID reuse protection."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine import cloud_ai
from engine.providers.base import DriverError
from engine.providers.colab import ColabDriver


class TestStopAndPidSafety(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(
            os.environ,
            {
                "XDG_STATE_HOME": self._tmp.name,
                "XDG_CONFIG_HOME": self._tmp.name,
            },
            clear=False,
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        self._tmp.cleanup()

    def test_colab_stop_raises_on_nonzero_exit(self) -> None:
        drv = ColabDriver()
        failed = subprocess.CompletedProcess(["colab", "stop"], 1, stdout="", stderr="network timeout")
        with mock.patch.object(drv, "is_available", return_value=(True, "")):
            with mock.patch.object(drv, "_run", return_value=failed):
                with self.assertRaises(DriverError):
                    drv.stop("sess-123")

    def test_colab_stop_succeeds_when_session_already_gone(self) -> None:
        drv = ColabDriver()
        gone = subprocess.CompletedProcess(["colab", "stop"], 1, stdout="", stderr="Session not found (404)")
        with mock.patch.object(drv, "is_available", return_value=(True, "")):
            with mock.patch.object(drv, "_run", return_value=gone):
                drv.stop("sess-gone")

    def test_stop_one_preserves_session_id_when_remote_stop_fails(self) -> None:
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "session_id": "sess-billable-42",
                    "unit": "active",
                    "phase": "ready",
                }
            },
            "providers": {},
            "last": "inkling-2-mini-colab",
        }
        cloud_ai.save_cloud_status(status, sync_bridge=False)

        fake_drv = mock.Mock()
        fake_drv.stop.side_effect = DriverError("503 service unavailable")
        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
            ok, err = cloud_ai._stop_one("inkling-2-mini-colab", status)

        self.assertFalse(ok)
        self.assertIn("503", err)
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["session_id"], "sess-billable-42")
        self.assertEqual(saved["unit"], "failed")
        self.assertEqual(saved["phase"], "stop_failed")

    def test_cmd_remove_refuses_to_drop_entry_when_stop_unconfirmed(self) -> None:
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "session_id": "sess-still-running",
                    "unit": "active",
                }
            },
            "providers": {},
            "last": "inkling-2-mini-colab",
        }
        cloud_ai.save_cloud_status(status, sync_bridge=False)

        fake_drv = mock.Mock()
        fake_drv.stop.side_effect = DriverError("offline")
        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
            with mock.patch.object(cloud_ai, "_refresh_list", return_value=[]):
                rc = cloud_ai.cmd_remove(argparse.Namespace(recipe="inkling-2-mini-colab"))

        self.assertEqual(rc, 1)
        saved = cloud_ai.load_cloud_status()["models"]
        self.assertIn("inkling-2-mini-colab", saved)
        self.assertEqual(saved["inkling-2-mini-colab"]["session_id"], "sess-still-running")

    def test_terminate_worker_refuses_reused_pid_with_wrong_identity(self) -> None:
        entry = {
            "runner_pid": 99999,
            "runner_pid_start": 12345,
        }
        with mock.patch.object(cloud_ai, "_pid_alive", return_value=True):
            with mock.patch.object(cloud_ai, "_proc_starttime", return_value=67890):
                with mock.patch("os.kill") as m_kill:
                    cloud_ai._terminate_worker(entry, "runner_pid", "runner")
                    m_kill.assert_not_called()

        # Even if starttime wasn't recorded, mismatched cmdline must prevent signaling.
        entry_no_start = {"runner_pid": 99999}
        with mock.patch.object(cloud_ai, "_pid_alive", return_value=True):
            with mock.patch.object(cloud_ai, "_proc_cmdline", return_value=["/usr/bin/firefox"]):
                with mock.patch("os.kill") as m_kill:
                    cloud_ai._terminate_worker(entry_no_start, "runner_pid", "runner")
                    m_kill.assert_not_called()

    def test_reconcile_stale_pids_preserves_session_id_on_stop_failure(self) -> None:
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "session_id": "sess-orphan-9",
                    "unit": "active",
                    "watchdog_pid": 999999,
                    "watchdog_pid_start": 111,
                }
            },
            "providers": {},
            "last": "inkling-2-mini-colab",
        }
        fake_drv = mock.Mock()
        fake_drv.stop.side_effect = DriverError("auth expired")
        with mock.patch.object(cloud_ai, "_pid_matches", return_value=False):
            with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
                updated = cloud_ai._reconcile_stale_pids(status)

        entry = updated["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["session_id"], "sess-orphan-9")
        self.assertEqual(entry["unit"], "failed")
        self.assertEqual(entry["phase"], "stop_failed")


if __name__ == "__main__":
    unittest.main()
