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
from engine.state import save_cloud_status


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
        save_cloud_status(status, sync_bridge=False)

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
        save_cloud_status(status, sync_bridge=False)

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

        # Legacy records without start ticks must NEVER be signaled even if cmdline looks like ssh/cloud_ai.py.
        entry_legacy_ssh = {"tunnel_pid": 99999, "session_id": "sess-1", "internal_port": 41234}
        with mock.patch.object(cloud_ai, "_pid_alive", return_value=True):
            with mock.patch.object(cloud_ai, "_proc_cmdline", return_value=["ssh", "user@unrelated-host"]):
                with mock.patch("os.kill") as m_kill:
                    cloud_ai._terminate_worker(entry_legacy_ssh, "tunnel_pid", "tunnel", rid="inkling-2-mini-colab")
                    m_kill.assert_not_called()

        # Even with matching start ticks, an unrelated SSH process without our tunnel fingerprint must not be signaled.
        entry_unrelated_ssh = {
            "tunnel_pid": 99999,
            "tunnel_pid_start": 12345,
            "session_id": "sess-1",
            "internal_port": 41234,
        }
        with mock.patch.object(cloud_ai, "_pid_alive", return_value=True):
            with mock.patch.object(cloud_ai, "_proc_starttime", return_value=12345):
                with mock.patch.object(cloud_ai, "_proc_cmdline", return_value=["ssh", "user@unrelated-host"]):
                    with mock.patch("os.kill") as m_kill:
                        cloud_ai._terminate_worker(entry_unrelated_ssh, "tunnel_pid", "tunnel", rid="inkling-2-mini-colab")
                        m_kill.assert_not_called()

    def test_cmd_use_blocks_replacing_unconfirmed_session_id(self) -> None:
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "session_id": "sess-unconfirmed-77",
                    "unit": "failed",
                    "phase": "stop_failed",
                }
            },
            "providers": {},
            "last": "inkling-2-mini-colab",
        }
        save_cloud_status(status, sync_bridge=False)

        fake_drv = mock.Mock()
        fake_drv.stop.side_effect = DriverError("still unreachable")
        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
            with mock.patch.object(cloud_ai, "_notify"):
                with mock.patch.object(cloud_ai, "_allocate_with_wait") as m_alloc:
                    rc = cloud_ai.cmd_use(
                        argparse.Namespace(
                            recipe="inkling-2-mini-colab",
                            kind=None,
                            provider="colab",
                            detach=False,
                            idle_stop_minutes=15,
                        )
                    )

        self.assertEqual(rc, 1)
        m_alloc.assert_not_called()
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["session_id"], "sess-unconfirmed-77")
        self.assertEqual(saved["phase"], "stop_failed")

    def test_reserve_recipe_blocks_concurrent_start_and_stale_updates(self) -> None:
        base = {
            "recipe": "inkling-2-mini-colab",
            "name": "Inkling 2 Mini",
            "provider": "colab",
            "unit": "activating",
            "runner_pid": 4242,
            "runner_pid_start": 7777,
        }
        status, res1 = cloud_ai._reserve_recipe("inkling-2-mini-colab", base)
        self.assertEqual(status["models"]["inkling-2-mini-colab"]["reservation_id"], res1)

        # A concurrent start while the first runner is alive must be rejected under status.lock.
        with mock.patch.object(cloud_ai, "_pid_matches", return_value=True):
            with self.assertRaises(cloud_ai._ReservationConflict):
                cloud_ai._reserve_recipe("inkling-2-mini-colab", dict(base, runner_pid=4243))

        # Stale updates using an old reservation_id must fail without overwriting the current record.
        with self.assertRaises(cloud_ai._ReservationLostError):
            cloud_ai._update_model_entry(
                status,
                "inkling-2-mini-colab",
                {"session_id": "sess-stale"},
                expected_reservation="wrong-reservation-id",
            )
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["reservation_id"], res1)
        self.assertIsNone(saved.get("session_id"))

    def test_stop_during_inflight_allocation_keeps_cancellation_pending_without_sigterm(self) -> None:
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "unit": "activating",
                    "phase": "allocating",
                    "runner_pid": 55555,
                    "runner_pid_start": 99999,
                    "reservation_id": "res-in-flight",
                    "session_id": None,
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(status, sync_bridge=False)

        with mock.patch.object(cloud_ai, "_pid_matches", return_value=True):
            with mock.patch("os.kill") as m_kill:
                ok, msg = cloud_ai._stop_one("inkling-2-mini-colab", status, cancel_wait_s=0.0)

        self.assertFalse(ok)
        self.assertIn("pending", msg.lower())
        m_kill.assert_not_called()
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["unit"], "deactivating")
        self.assertEqual(saved["phase"], "cancelling")
        self.assertTrue(saved["cancel_requested"])
        self.assertEqual(saved["reservation_id"], "res-in-flight")
        self.assertEqual(saved["runner_pid"], 55555)

    def test_cmd_use_records_and_stops_session_when_cancelled_mid_provision(self) -> None:
        from engine.providers.base import SessionHandle

        fake_drv = mock.Mock()
        fake_drv.stop.side_effect = DriverError("transient stop error")

        def fake_allocate(*_args, **_kwargs):
            # Simulate Stop arriving while provision() is in flight on the provider.
            def _mark_cancel(rec):
                rec["models"]["inkling-2-mini-colab"]["cancel_requested"] = True
                rec["models"]["inkling-2-mini-colab"]["unit"] = "deactivating"

            cloud_ai.mutate_cloud_status(_mark_cancel, sync_bridge=False)
            sess = SessionHandle(
                provider="colab",
                session_id="sess-created-during-cancel",
                gpu="A100",
                recipe_id="inkling-2-mini-colab",
                remote_port=8888,
                local_port=18110,
                log_path="/tmp/test.log",
            )
            return sess, fake_drv, "colab", "A100"

        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
            with mock.patch.object(cloud_ai, "_allocate_with_wait", side_effect=fake_allocate):
                with mock.patch.object(cloud_ai, "_notify"):
                    rc = cloud_ai.cmd_use(
                        argparse.Namespace(
                            recipe="inkling-2-mini-colab",
                            kind=None,
                            provider="colab",
                            detach=False,
                            idle_stop_minutes=15,
                        )
                    )

        self.assertEqual(rc, 1)
        fake_drv.stop.assert_called_once_with("sess-created-during-cancel")
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["session_id"], "sess-created-during-cancel")
        self.assertEqual(saved["unit"], "failed")
        self.assertEqual(saved["phase"], "stop_failed")
        self.assertFalse(saved["cancel_requested"])

    def test_reconcile_marks_stop_failed_if_cancelled_runner_dies_before_confirming(self) -> None:
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "unit": "deactivating",
                    "phase": "cancelling",
                    "cancel_requested": True,
                    "runner_pid": 999999,
                    "runner_pid_start": 12345,
                    "session_id": None,
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(status, sync_bridge=False)
        with mock.patch.object(cloud_ai, "_pid_matches", return_value=False):
            updated = cloud_ai._reconcile_stale_pids()

        entry = updated["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["unit"], "failed")
        self.assertEqual(entry["phase"], "stop_failed")

    def test_reconcile_merges_without_erasing_concurrent_reservation_or_changed_entry(self) -> None:
        initial = {
            "schema": 1,
            "models": {
                "ace-step-1.5-turbo-colab": {
                    "recipe": "ace-step-1.5-turbo-colab",
                    "name": "ACE-Step",
                    "provider": "colab",
                    "unit": "active",
                    "watchdog_pid": 888888,
                    "watchdog_pid_start": 1001,
                    "session_id": "sess-dead-ace",
                    "reservation_id": "res-ace-old",
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(initial, sync_bridge=False)

        fake_drv = mock.Mock()

        def stop_side_effect(sid: str) -> None:
            # While provider cleanup runs for ACE-Step, a concurrent start reserves Inkling!
            cloud_ai._reserve_recipe(
                "inkling-2-mini-colab",
                {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "unit": "activating",
                    "runner_pid": 424242,
                    "runner_pid_start": 2002,
                    "session_id": "sess-live-inkling",
                },
            )

        fake_drv.stop.side_effect = stop_side_effect
        with mock.patch.object(cloud_ai, "_pid_matches", return_value=False):
            with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
                with mock.patch.object(cloud_ai, "_notify"):
                    final = cloud_ai._reconcile_stale_pids()

        self.assertEqual(final["models"]["ace-step-1.5-turbo-colab"]["unit"], "inactive")
        self.assertIsNone(final["models"]["ace-step-1.5-turbo-colab"]["session_id"])
        # Concurrent reservation on unrelated recipe MUST be preserved!
        self.assertIn("inkling-2-mini-colab", final["models"])
        self.assertEqual(final["models"]["inkling-2-mini-colab"]["session_id"], "sess-live-inkling")
        self.assertEqual(final["models"]["inkling-2-mini-colab"]["unit"], "activating")

    def test_reconcile_skips_commit_when_same_recipe_mutated_during_cleanup(self) -> None:
        initial = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "unit": "active",
                    "watchdog_pid": 888888,
                    "watchdog_pid_start": 1001,
                    "session_id": "sess-old",
                    "reservation_id": "res-old",
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(initial, sync_bridge=False)

        fake_drv = mock.Mock()

        def stop_side_effect(_sid: str) -> None:
            # While provider cleanup runs, the same recipe gets a brand-new reservation + session.
            def _replace(rec):
                rec["models"]["inkling-2-mini-colab"].update(
                    {
                        "unit": "activating",
                        "reservation_id": "res-brand-new",
                        "session_id": "sess-brand-new",
                        "runner_pid": 77777,
                        "runner_pid_start": 55555,
                    }
                )

            cloud_ai.mutate_cloud_status(_replace, sync_bridge=False)

        fake_drv.stop.side_effect = stop_side_effect
        with mock.patch.object(cloud_ai, "_pid_matches", return_value=False):
            with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
                with mock.patch.object(cloud_ai, "_notify"):
                    final = cloud_ai._reconcile_stale_pids()

        entry = final["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["reservation_id"], "res-brand-new")
        self.assertEqual(entry["session_id"], "sess-brand-new")
        self.assertEqual(entry["unit"], "activating")

    def test_reconcile_recovers_stuck_deactivating_when_stopper_died(self) -> None:
        initial = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "unit": "deactivating",
                    "runner_pid": None,
                    "stopper_pid": 777777,
                    "stopper_pid_start": 4444,
                    "session_id": "sess-stuck-stop",
                    "reservation_id": "stop-tok-1",
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(initial, sync_bridge=False)

        fake_drv = mock.Mock()
        with mock.patch.object(cloud_ai, "_pid_matches", return_value=False):
            with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
                with mock.patch.object(cloud_ai, "_notify"):
                    final = cloud_ai._reconcile_stale_pids()

        fake_drv.stop.assert_called_once_with("sess-stuck-stop")
        entry = final["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["unit"], "inactive")
        self.assertIsNone(entry["session_id"])
        self.assertIsNone(entry["stopper_pid"])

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
        save_cloud_status(status, sync_bridge=False)
        fake_drv = mock.Mock()
        fake_drv.stop.side_effect = DriverError("auth expired")
        with mock.patch.object(cloud_ai, "_pid_matches", return_value=False):
            with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
                updated = cloud_ai._reconcile_stale_pids()

        entry = updated["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["session_id"], "sess-orphan-9")
        self.assertEqual(entry["unit"], "failed")
        self.assertEqual(entry["phase"], "stop_failed")

    def test_reconcile_cleans_up_when_tunnel_dies_while_watchdog_survives(self) -> None:
        status = {
            "schema": 1,
            "models": {
                "ace-step-1.5-turbo-runpod": {
                    "recipe": "ace-step-1.5-turbo-runpod",
                    "name": "ACE-Step 1.5 Turbo",
                    "provider": "runpod",
                    "session_id": "pod-died-1",
                    "unit": "active",
                    "phase": "ready",
                    "watchdog_pid": 88888,
                    "watchdog_pid_start": 555,
                    "tunnel_pid": 77777,
                    "tunnel_pid_start": 444,
                    "internal_port": 33849,
                }
            },
            "providers": {},
            "last": "ace-step-1.5-turbo-runpod",
        }
        save_cloud_status(status, sync_bridge=False)
        fake_drv = mock.Mock()
        killed: list[tuple[str, str]] = []

        def fake_pid_matches(pid, start, role=None, **_kw):
            # Watchdog is still alive, but the SSH tunnel died remotely.
            if role == "watchdog" and pid == 88888 and start == 555:
                return True
            return False

        def fake_terminate(entry, pid_key, role, rid=None):
            killed.append((pid_key, role))

        with mock.patch.object(cloud_ai, "_pid_matches", side_effect=fake_pid_matches):
            with mock.patch.object(cloud_ai, "_terminate_worker", side_effect=fake_terminate):
                with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
                    updated = cloud_ai._reconcile_stale_pids()

        fake_drv.stop.assert_called_once_with("pod-died-1")
        self.assertIn(("watchdog_pid", "watchdog"), killed)
        entry = updated["models"]["ace-step-1.5-turbo-runpod"]
        self.assertEqual(entry["unit"], "inactive")
        self.assertEqual(entry["phase"], "stopped")
        self.assertIsNone(entry["session_id"])
        self.assertIsNone(entry["watchdog_pid"])
        self.assertIsNone(entry["tunnel_pid"])

    def test_cmd_usage_merges_single_provider_without_wiping_other_providers(self) -> None:
        from engine.state import load_cloud_usage, save_cloud_usage

        save_cloud_usage(
            {
                "colab": {
                    "provider": "colab",
                    "authenticated": True,
                    "remaining": 500.0,
                    "unit": "CU",
                    "error": "",
                }
            }
        )
        fake_rp = mock.Mock()
        fake_rp.usage.return_value = mock.Mock(
            provider="runpod",
            authenticated=True,
            remaining=15.0,
            total=None,
            burn_rate_per_hour=0.0,
            unit="USD",
            eligible_gpus=[],
            active_sessions=[],
            error="",
        )
        args = mock.Mock(provider="runpod", json=True)
        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_rp):
            rc = cloud_ai.cmd_usage(args)

        self.assertEqual(rc, 0)
        stored = load_cloud_usage()
        self.assertIn("colab", stored)
        self.assertTrue(stored["colab"]["authenticated"])
        self.assertEqual(stored["colab"]["remaining"], 500.0)
        self.assertIn("runpod", stored)
        self.assertEqual(stored["runpod"]["remaining"], 15.0)

    def test_cmd_login_key_stdin_rejects_oauth_provider_cleanly(self) -> None:
        import io

        args = mock.Mock(provider="colab", key_stdin=True)
        err_buf = io.StringIO()
        with mock.patch("sys.stderr", err_buf):
            rc = cloud_ai.cmd_login(args)

        self.assertEqual(rc, 1)
        self.assertIn("Error:", err_buf.getvalue())
        self.assertIn("API key", err_buf.getvalue())

    def test_cmd_use_records_uncertain_session_id_and_never_provisions_second_pod(self) -> None:
        fake_drv = mock.Mock()
        fake_drv.check_availability.return_value = None
        fake_drv.provision.side_effect = DriverError(
            "RunPod pod pod_billable_42 did not expose direct SSH within 600s",
            capacity=False,
            uncertain_session_id="pod_billable_42",
        )
        args = mock.Mock(
            recipe="inkling-2-mini-runpod",
            provider="runpod",
            detach=False,
            idle_stop_minutes=15,
            wait_for_gpu=600,
        )
        orig_alloc = cloud_ai._allocate_with_wait
        with (
            mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv),
            mock.patch.object(
                cloud_ai,
                "_allocate_with_wait",
                wraps=lambda *a, **kw: orig_alloc(*a, **{**kw, "driver_getter": lambda _p: fake_drv}),
            ),
            mock.patch.object(cloud_ai, "_load_live_pricing", return_value={}),
            mock.patch.object(cloud_ai, "_notify"),
        ):
            rc = cloud_ai.cmd_use(args)

        self.assertEqual(rc, 1)
        self.assertEqual(fake_drv.provision.call_count, 1)
        st = cloud_ai.load_cloud_status()
        entry = st["models"]["inkling-2-mini-runpod"]
        self.assertEqual(entry["session_id"], "pod_billable_42")
        self.assertEqual(entry["unit"], "failed")
        self.assertEqual(entry["phase"], "stop_failed")
        self.assertIn("pod_billable_42", st.get("unconfirmed_sessions") or {})

    def test_stop_preserves_uncertain_name_until_provider_confirms_or_explicit_confirm_clear(self) -> None:
        token = "name:omarchy-inkling-2-mini-runpod-1700000000-abc123"
        save_cloud_status(
            {
                "schema": 1,
                "models": {
                    "inkling-2-mini-runpod": {
                        "recipe": "inkling-2-mini-runpod",
                        "name": "Inkling 2 Mini",
                        "provider": "runpod",
                        "unit": "failed",
                        "phase": "stop_failed",
                        "session_id": token,
                    }
                },
                "unconfirmed_sessions": {
                    token: {
                        "session_id": token,
                        "provider": "runpod",
                        "recipe": "inkling-2-mini-runpod",
                        "error": "uncertain",
                    }
                },
                "providers": {},
                "last": None,
            },
            sync_bridge=False,
        )

        not_found_err = DriverError("No pod found")
        setattr(not_found_err, "uncertain_not_found", True)
        fake_drv = mock.Mock()
        fake_drv.stop.side_effect = not_found_err

        # 1. Ordinary Stop MUST preserve the pending name token when lookup returns empty.
        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
            ok, _err = cloud_ai._stop_one("inkling-2-mini-runpod", cloud_ai.load_cloud_status())
        self.assertFalse(ok)
        st = cloud_ai.load_cloud_status()
        self.assertEqual(st["models"]["inkling-2-mini-runpod"]["session_id"], token)
        self.assertIn(token, st.get("unconfirmed_sessions") or {})

        # 2. Network error with --confirm-clear MUST STILL preserve (only uncertain_not_found may clear).
        fake_drv.stop.side_effect = DriverError("network offline")
        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
            ok_net, _ = cloud_ai._stop_one("inkling-2-mini-runpod", cloud_ai.load_cloud_status(), confirm_clear=True)
        self.assertFalse(ok_net)
        st = cloud_ai.load_cloud_status()
        self.assertEqual(st["models"]["inkling-2-mini-runpod"]["session_id"], token)

        # 3. Explicit --confirm-clear after empty provider lookup resolves and clears both status and unconfirmed_sessions.
        fake_drv.stop.side_effect = not_found_err
        with mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv):
            ok_clear, _ = cloud_ai._stop_one("inkling-2-mini-runpod", cloud_ai.load_cloud_status(), confirm_clear=True)
            retry_ok = cloud_ai._retry_unconfirmed_sessions({"inkling-2-mini-runpod"}, confirm_clear=True)
        self.assertTrue(ok_clear)
        self.assertTrue(retry_ok)
        st = cloud_ai.load_cloud_status()
        self.assertIsNone(st["models"]["inkling-2-mini-runpod"]["session_id"])
        self.assertEqual(st["models"]["inkling-2-mini-runpod"]["unit"], "inactive")
        self.assertNotIn(token, st.get("unconfirmed_sessions") or {})

    def test_cmd_use_sends_ephemeral_remote_key_never_shared_local_key(self) -> None:
        import io
        from engine.providers.base import SessionHandle, TunnelHandle
        from engine.state import ensure_api_key

        _, shared_local_key = ensure_api_key()
        seen_bootstrap_keys: list[str] = []
        stdin_chunks: list[bytes] = []

        class _CaptureStdin:
            def write(self, data: bytes) -> int:
                stdin_chunks.append(data)
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        fake_wd = mock.Mock(pid=54321)
        fake_wd.stdin = _CaptureStdin()
        seen_wd_argv: list[str] = []

        fake_drv = mock.Mock()
        fake_drv.check_availability.return_value = True
        fake_drv.provision.return_value = SessionHandle(
            provider="runpod",
            session_id="pod_ephem_1",
            gpu="A40",
            recipe_id="inkling-2-mini-runpod",
            remote_port=8888,
            local_port=8888,
            log_path="/tmp/test.log",
        )
        fake_drv.bootstrap.side_effect = lambda _s, _rt, _r, api_key, on_progress=None: seen_bootstrap_keys.append(api_key)
        fake_drv.open_tunnel.return_value = TunnelHandle(local_port=40123, remote_port=8888, pid=54320)

        def fake_popen(argv, **kwargs):
            seen_wd_argv.extend(argv)
            return fake_wd

        orig_alloc = cloud_ai._allocate_with_wait
        args = mock.Mock(
            recipe="inkling-2-mini-runpod",
            provider="runpod",
            detach=False,
            idle_stop_minutes=15,
            wait_for_gpu=60,
        )
        with (
            mock.patch.object(cloud_ai, "get_driver", return_value=fake_drv),
            mock.patch.object(
                cloud_ai,
                "_allocate_with_wait",
                wraps=lambda *a, **kw: orig_alloc(*a, **{**kw, "driver_getter": lambda _p: fake_drv}),
            ),
            mock.patch.object(cloud_ai, "_load_live_pricing", return_value={}),
            mock.patch.object(cloud_ai, "_refresh_list", return_value=[]),
            mock.patch.object(cloud_ai, "_notify"),
            mock.patch.object(cloud_ai.subprocess, "Popen", side_effect=fake_popen),
        ):
            rc = cloud_ai.cmd_use(args)

        self.assertEqual(rc, 0)
        self.assertEqual(len(seen_bootstrap_keys), 1)
        remote_key = seen_bootstrap_keys[0]
        self.assertTrue(len(remote_key) >= 32)
        self.assertNotEqual(remote_key, shared_local_key)
        self.assertNotIn(remote_key, seen_wd_argv)
        self.assertNotIn(shared_local_key, seen_wd_argv)
        self.assertIn("--remote-key-stdin", seen_wd_argv)
        self.assertEqual(b"".join(stdin_chunks).decode("utf-8").strip(), remote_key)


if __name__ == "__main__":
    unittest.main()
