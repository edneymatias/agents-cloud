"""Zero-mock integration tests for confirmed stops, PID safety, reconciler, and full watchdog lifecycle."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import unittest
from pathlib import Path

from engine import cloud_ai
from engine.providers.base import DriverError
from engine.providers.colab import ColabDriver
from engine.providers.runpod import RunPodDriver
from engine.state import ensure_api_key, load_cloud_usage, save_cloud_status, save_cloud_usage
from engine.tests.helpers import (
    LocalRunPodServer,
    LocalSSHD,
    ScopedEnv,
    free_port,
    wait_until,
    write_executable,
    xdg_env,
)


class TestStopAndPidSafety(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._env = ScopedEnv(xdg_env(self._root))
        self._env.__enter__()
        self._spawned: list[subprocess.Popen] = []

    def tearDown(self) -> None:
        for proc in self._spawned:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2)
                    except OSError:
                        pass
        self._env.__exit__(None, None, None)
        self._tmp.cleanup()

    def _spawn(self, argv: list[str], **kwargs) -> subprocess.Popen:
        proc = subprocess.Popen(argv, **kwargs)
        self._spawned.append(proc)
        return proc

    def _spawn_sleeper(self, extra_args: list[str]) -> tuple[subprocess.Popen, int]:
        proc = self._spawn(
            [sys.executable, "-c", "import time; time.sleep(60)", *extra_args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        start = cloud_ai._proc_starttime(proc.pid)
        self.assertIsNotNone(start)
        return proc, int(start)

    def _spawn_exited(self) -> tuple[int, int]:
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        start = cloud_ai._proc_starttime(proc.pid) or 1
        proc.wait(timeout=5)
        return proc.pid, int(start)

    def test_colab_stop_raises_on_nonzero_exit(self) -> None:
        stub = write_executable(
            self._root / "colab_stop_fail",
            "#!/usr/bin/env bash\necho 'network timeout' >&2\nexit 1\n",
        )
        drv = ColabDriver(cli_bin=str(stub))
        with self.assertRaises(DriverError):
            drv.stop("sess-123")

    def test_colab_stop_succeeds_when_session_already_gone(self) -> None:
        stub = write_executable(
            self._root / "colab_stop_gone",
            "#!/usr/bin/env bash\necho 'Session not found (404)' >&2\nexit 1\n",
        )
        drv = ColabDriver(cli_bin=str(stub))
        drv.stop("sess-gone")

    def test_stop_one_preserves_session_id_when_remote_stop_fails(self) -> None:
        stub = write_executable(
            self._root / "colab_503",
            "#!/usr/bin/env bash\necho '503 service unavailable' >&2\nexit 1\n",
        )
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

        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
            ok, err = cloud_ai._stop_one("inkling-2-mini-colab", status)

        self.assertFalse(ok)
        self.assertIn("503", err)
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["session_id"], "sess-billable-42")
        self.assertEqual(saved["unit"], "failed")
        self.assertEqual(saved["phase"], "stop_failed")

    def test_cmd_remove_refuses_to_drop_entry_when_stop_unconfirmed(self) -> None:
        stub = write_executable(
            self._root / "colab_offline",
            "#!/usr/bin/env bash\necho 'offline' >&2\nexit 1\n",
        )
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

        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
            rc = cloud_ai.cmd_remove(argparse.Namespace(recipe="inkling-2-mini-colab"))

        self.assertEqual(rc, 1)
        saved = cloud_ai.load_cloud_status()["models"]
        self.assertIn("inkling-2-mini-colab", saved)
        self.assertEqual(saved["inkling-2-mini-colab"]["session_id"], "sess-still-running")

    def test_terminate_worker_enforces_real_proc_identity_and_signals_matching_worker(self) -> None:
        # 1. Real unrelated sleeper: wrong starttime MUST NOT be signaled.
        unrelated, real_start = self._spawn_sleeper(["user@unrelated-host"])
        cloud_ai._terminate_worker(
            {"runner_pid": unrelated.pid, "runner_pid_start": real_start + 999},
            "runner_pid",
            "runner",
        )
        time.sleep(0.05)
        self.assertIsNone(unrelated.poll())

        # 2. Legacy record without start ticks MUST NOT be signaled.
        cloud_ai._terminate_worker(
            {"tunnel_pid": unrelated.pid, "session_id": "sess-1", "internal_port": 41234},
            "tunnel_pid",
            "tunnel",
            rid="inkling-2-mini-colab",
        )
        time.sleep(0.05)
        self.assertIsNone(unrelated.poll())

        # 3. Matching starttime, but cmdline lacks our tunnel fingerprint -> MUST NOT be signaled.
        cloud_ai._terminate_worker(
            {
                "tunnel_pid": unrelated.pid,
                "tunnel_pid_start": real_start,
                "session_id": "sess-1",
                "internal_port": 41234,
            },
            "tunnel_pid",
            "tunnel",
            rid="inkling-2-mini-colab",
        )
        time.sleep(0.05)
        self.assertIsNone(unrelated.poll())

        # 4. Real process WITH matching starttime AND tunnel fingerprint -> MUST receive real SIGTERM and exit!
        matching, match_start = self._spawn_sleeper(["-L", "127.0.0.1:41234:127.0.0.1:8888", "sess-1"])
        cloud_ai._terminate_worker(
            {
                "tunnel_pid": matching.pid,
                "tunnel_pid_start": match_start,
                "session_id": "sess-1",
                "internal_port": 41234,
            },
            "tunnel_pid",
            "tunnel",
            rid="inkling-2-mini-colab",
        )
        self.assertTrue(wait_until(lambda: matching.poll() is not None, timeout_s=3.0))

    def test_cmd_use_blocks_replacing_unconfirmed_session_id(self) -> None:
        new_called = self._root / "new_called"
        stub = write_executable(
            self._root / "colab_stop_unreachable",
            f"#!/usr/bin/env bash\n"
            f'if [ "$1" = "new" ]; then touch "{new_called}"; exit 0; fi\n'
            f"echo 'still unreachable' >&2\n"
            f"exit 1\n",
        )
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

        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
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
        self.assertFalse(new_called.exists())
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["session_id"], "sess-unconfirmed-77")
        self.assertEqual(saved["phase"], "stop_failed")

    def test_reserve_recipe_blocks_concurrent_start_and_stale_updates(self) -> None:
        runner, runner_start = self._spawn_sleeper(["cloud_ai.py", "use", "inkling-2-mini-colab"])
        base = {
            "recipe": "inkling-2-mini-colab",
            "name": "Inkling 2 Mini",
            "provider": "colab",
            "unit": "activating",
            "runner_pid": runner.pid,
            "runner_pid_start": runner_start,
        }
        status, res1 = cloud_ai._reserve_recipe("inkling-2-mini-colab", base)
        self.assertEqual(status["models"]["inkling-2-mini-colab"]["reservation_id"], res1)

        # Real /proc check sees live matching runner_pid -> rejects concurrent start under status.lock.
        with self.assertRaises(cloud_ai._ReservationConflict):
            cloud_ai._reserve_recipe("inkling-2-mini-colab", dict(base, runner_pid=os.getpid()))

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
        runner, runner_start = self._spawn_sleeper(["cloud_ai.py", "use", "inkling-2-mini-colab"])
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "unit": "activating",
                    "phase": "allocating",
                    "runner_pid": runner.pid,
                    "runner_pid_start": runner_start,
                    "reservation_id": "res-in-flight",
                    "session_id": None,
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(status, sync_bridge=False)

        ok, msg = cloud_ai._stop_one("inkling-2-mini-colab", status, cancel_wait_s=0.0)
        time.sleep(0.05)

        self.assertFalse(ok)
        self.assertIn("pending", msg.lower())
        self.assertIsNone(runner.poll(), "In-flight runner must NOT receive SIGTERM during cooperative cancel")
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertEqual(saved["unit"], "deactivating")
        self.assertEqual(saved["phase"], "cancelling")
        self.assertTrue(saved["cancel_requested"])
        self.assertEqual(saved["reservation_id"], "res-in-flight")
        self.assertEqual(saved["runner_pid"], runner.pid)

    def test_cmd_use_records_and_stops_session_when_cancelled_mid_provision(self) -> None:
        stop_log = self._root / "mid_cancel_stop.log"
        # Real executable `colab` stub: during `colab new`, flips cancel_requested=True in status.json
        # (just like a concurrent `stop` command), then succeeds; on `colab stop`, logs session and fails!
        stub = write_executable(
            self._root / "colab_mid_cancel",
            f"#!/usr/bin/env bash\n"
            f'if [ "$1" = "new" ]; then\n'
            f'  "{sys.executable}" -c \'\n'
            f"from engine import cloud_ai\n"
            f"def _mark(rec):\n"
            f"    rec[\"models\"][\"inkling-2-mini-colab\"][\"cancel_requested\"] = True\n"
            f"    rec[\"models\"][\"inkling-2-mini-colab\"][\"unit\"] = \"deactivating\"\n"
            f"cloud_ai.mutate_cloud_status(_mark, sync_bridge=False)\n"
            f"'\n"
            f'  echo "[colab] Session READY."\n'
            f"  exit 0\n"
            f"fi\n"
            f'if [ "$1" = "stop" ]; then\n'
            f'  echo "$*" >> "{stop_log}"\n'
            f'  echo "transient stop error" >&2\n'
            f"  exit 1\n"
            f"fi\n"
            f"exit 0\n",
        )
        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
            rc = cloud_ai.cmd_use(
                argparse.Namespace(
                    recipe="inkling-2-mini-colab",
                    kind=None,
                    provider="colab",
                    detach=False,
                    idle_stop_minutes=15,
                    wait_for_gpu=10,
                )
            )

        self.assertEqual(rc, 1)
        self.assertTrue(stop_log.is_file())
        saved = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-colab"]
        self.assertTrue(str(saved["session_id"]).startswith("omarchy-inkling-2-mini-colab-"))
        self.assertIn(saved["session_id"], stop_log.read_text(encoding="utf-8"))
        self.assertEqual(saved["unit"], "failed")
        self.assertEqual(saved["phase"], "stop_failed")
        self.assertFalse(saved["cancel_requested"])

    def test_reconcile_marks_stop_failed_if_cancelled_runner_dies_before_confirming(self) -> None:
        dead_pid, dead_start = self._spawn_exited()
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
                    "runner_pid": dead_pid,
                    "runner_pid_start": dead_start,
                    "session_id": None,
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(status, sync_bridge=False)

        updated = cloud_ai._reconcile_stale_pids()
        entry = updated["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["unit"], "failed")
        self.assertEqual(entry["phase"], "stop_failed")

    def test_reconcile_merges_without_erasing_concurrent_reservation_or_changed_entry(self) -> None:
        dead_pid, dead_start = self._spawn_exited()
        live_runner, live_start = self._spawn_sleeper(["cloud_ai.py", "use", "inkling-2-mini-runpod"])

        initial = {
            "schema": 1,
            "models": {
                "ace-step-1.5-turbo-runpod": {
                    "recipe": "ace-step-1.5-turbo-runpod",
                    "name": "ACE-Step",
                    "provider": "runpod",
                    "unit": "active",
                    "watchdog_pid": dead_pid,
                    "watchdog_pid_start": dead_start,
                    "session_id": "pod-dead-ace",
                    "reservation_id": "res-ace-old",
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(initial, sync_bridge=False)

        def handler(method, path, _query, _headers, _body):
            if method == "DELETE" and path == "/v2/pods/pod-dead-ace":
                # Concurrently reserve an unrelated recipe while DELETE is in flight!
                cloud_ai._reserve_recipe(
                    "inkling-2-mini-runpod",
                    {
                        "recipe": "inkling-2-mini-runpod",
                        "name": "Inkling 2 Mini",
                        "provider": "runpod",
                        "unit": "activating",
                        "runner_pid": live_runner.pid,
                        "runner_pid_start": live_start,
                        "session_id": "pod-live-inkling",
                    },
                )
                return 200, {}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                final = cloud_ai._reconcile_stale_pids()

        self.assertEqual(final["models"]["ace-step-1.5-turbo-runpod"]["unit"], "inactive")
        self.assertIsNone(final["models"]["ace-step-1.5-turbo-runpod"]["session_id"])
        self.assertIn("inkling-2-mini-runpod", final["models"])
        self.assertEqual(final["models"]["inkling-2-mini-runpod"]["session_id"], "pod-live-inkling")
        self.assertEqual(final["models"]["inkling-2-mini-runpod"]["unit"], "activating")

    def test_reconcile_skips_commit_when_same_recipe_mutated_during_cleanup(self) -> None:
        dead_pid, dead_start = self._spawn_exited()
        live_runner, live_start = self._spawn_sleeper(["cloud_ai.py", "use", "inkling-2-mini-runpod"])

        initial = {
            "schema": 1,
            "models": {
                "inkling-2-mini-runpod": {
                    "recipe": "inkling-2-mini-runpod",
                    "name": "Inkling 2 Mini",
                    "provider": "runpod",
                    "unit": "active",
                    "watchdog_pid": dead_pid,
                    "watchdog_pid_start": dead_start,
                    "session_id": "pod-old",
                    "reservation_id": "res-old",
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(initial, sync_bridge=False)

        def handler(method, path, _query, _headers, _body):
            if method == "DELETE" and path == "/v2/pods/pod-old":
                def _replace(rec):
                    rec["models"]["inkling-2-mini-runpod"].update(
                        {
                            "unit": "activating",
                            "reservation_id": "res-brand-new",
                            "session_id": "pod-brand-new",
                            "runner_pid": live_runner.pid,
                            "runner_pid_start": live_start,
                        }
                    )

                cloud_ai.mutate_cloud_status(_replace, sync_bridge=False)
                return 200, {}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                final = cloud_ai._reconcile_stale_pids()

        entry = final["models"]["inkling-2-mini-runpod"]
        self.assertEqual(entry["reservation_id"], "res-brand-new")
        self.assertEqual(entry["session_id"], "pod-brand-new")
        self.assertEqual(entry["unit"], "activating")

    def test_reconcile_recovers_stuck_deactivating_when_stopper_died(self) -> None:
        dead_pid, dead_start = self._spawn_exited()
        stop_log = self._root / "stuck_stop.log"
        stub = write_executable(
            self._root / "colab_ok_stop",
            f'#!/usr/bin/env bash\necho "$*" >> "{stop_log}"\nexit 0\n',
        )
        initial = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "unit": "deactivating",
                    "runner_pid": None,
                    "stopper_pid": dead_pid,
                    "stopper_pid_start": dead_start,
                    "session_id": "sess-stuck-stop",
                    "reservation_id": "stop-tok-1",
                }
            },
            "providers": {},
            "last": None,
        }
        save_cloud_status(initial, sync_bridge=False)

        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
            final = cloud_ai._reconcile_stale_pids()

        self.assertIn("sess-stuck-stop", stop_log.read_text(encoding="utf-8"))
        entry = final["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["unit"], "inactive")
        self.assertIsNone(entry["session_id"])
        self.assertIsNone(entry["stopper_pid"])

    def test_reconcile_stale_pids_preserves_session_id_on_stop_failure(self) -> None:
        dead_pid, dead_start = self._spawn_exited()
        stub = write_executable(
            self._root / "colab_auth_expired",
            "#!/usr/bin/env bash\necho 'auth expired' >&2\nexit 1\n",
        )
        status = {
            "schema": 1,
            "models": {
                "inkling-2-mini-colab": {
                    "recipe": "inkling-2-mini-colab",
                    "name": "Inkling 2 Mini",
                    "provider": "colab",
                    "session_id": "sess-orphan-9",
                    "unit": "active",
                    "watchdog_pid": dead_pid,
                    "watchdog_pid_start": dead_start,
                }
            },
            "providers": {},
            "last": "inkling-2-mini-colab",
        }
        save_cloud_status(status, sync_bridge=False)

        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
            updated = cloud_ai._reconcile_stale_pids()

        entry = updated["models"]["inkling-2-mini-colab"]
        self.assertEqual(entry["session_id"], "sess-orphan-9")
        self.assertEqual(entry["unit"], "failed")
        self.assertEqual(entry["phase"], "stop_failed")

    def test_reconcile_retries_stop_failed_and_cleans_up_once_provider_recovers(self) -> None:
        stop_calls = self._root / "reconcile_stop_calls.log"
        stub = write_executable(
            self._root / "colab_recover_stop",
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "stop" ]; then\n'
            f'  echo "$*" >> "{stop_calls}"\n'
            '  echo "[colab] Session terminated."\n'
            "  exit 0\n"
            "fi\n"
            "exit 0\n",
        )
        save_cloud_status(
            {
                "schema": 1,
                "models": {
                    "z-image-turbo-colab": {
                        "recipe": "z-image-turbo-colab",
                        "name": "Z-Image Turbo",
                        "provider": "colab",
                        "session_id": "omarchy-z-image-turbo-colab-99",
                        "unit": "failed",
                        "phase": "stop_failed",
                        "error": "Stop unconfirmed: Aborted.",
                        "runner_pid": None,
                        "stopper_pid": None,
                    }
                },
                "unconfirmed_sessions": {
                    "omarchy-z-image-turbo-colab-99": {
                        "session_id": "omarchy-z-image-turbo-colab-99",
                        "provider": "colab",
                        "recipe": "z-image-turbo-colab",
                        "error": "Aborted.",
                    }
                },
                "providers": {},
                "last": "z-image-turbo-colab",
            },
            sync_bridge=False,
        )
        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
            updated = cloud_ai._reconcile_stale_pids()

        self.assertTrue(stop_calls.is_file())
        self.assertIn("omarchy-z-image-turbo-colab-99", stop_calls.read_text(encoding="utf-8"))
        entry = updated["models"]["z-image-turbo-colab"]
        self.assertEqual(entry["unit"], "inactive")
        self.assertEqual(entry["phase"], "stopped")
        self.assertIsNone(entry["session_id"])
        self.assertEqual(entry["error"], "")
        self.assertNotIn("omarchy-z-image-turbo-colab-99", updated.get("unconfirmed_sessions") or {})

    def test_reconcile_cleans_up_when_real_tunnel_dies_while_real_watchdog_survives(self) -> None:
        listen_port = free_port()
        target_port = free_port()
        deletes: list[str] = []

        def handler(method, path, _query, _headers, _body):
            if method == "DELETE" and path == "/v2/pods/pod-died-1":
                deletes.append(path)
                return 200, {}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                # Spawn a REAL watchdog subprocess AND a REAL tunnel process!
                wd = self._spawn(
                    [
                        sys.executable,
                        str(Path("engine/cloud_ai.py").resolve()),
                        "_watchdog",
                        "ace-step-1.5-turbo-runpod",
                        "--listen-port",
                        str(listen_port),
                        "--target-port",
                        str(target_port),
                        "--idle-stop-minutes",
                        "15",
                        "--poll-interval",
                        "1.0",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                tun, tun_start = self._spawn_sleeper([f"127.0.0.1:{target_port}:127.0.0.1:8085", "pod-died-1"])
                wd_start = cloud_ai._proc_starttime(wd.pid)
                self.assertIsNotNone(wd_start)

                save_cloud_status(
                    {
                        "schema": 1,
                        "models": {
                            "ace-step-1.5-turbo-runpod": {
                                "recipe": "ace-step-1.5-turbo-runpod",
                                "name": "ACE-Step 1.5 Turbo",
                                "provider": "runpod",
                                "session_id": "pod-died-1",
                                "unit": "active",
                                "phase": "ready",
                                "watchdog_pid": wd.pid,
                                "watchdog_pid_start": int(wd_start),
                                "tunnel_pid": tun.pid,
                                "tunnel_pid_start": tun_start,
                                "internal_port": target_port,
                            }
                        },
                        "providers": {},
                        "last": "ace-step-1.5-turbo-runpod",
                    },
                    sync_bridge=False,
                )

                # Kill ONLY the real tunnel process; real watchdog stays alive.
                tun.kill()
                tun.wait(timeout=3)

                updated = cloud_ai._reconcile_stale_pids()

                self.assertEqual(deletes, ["/v2/pods/pod-died-1"])
                self.assertTrue(
                    wait_until(lambda: wd.poll() is not None, timeout_s=3.0),
                    "Reconciler must send real SIGTERM to surviving watchdog process",
                )
                entry = updated["models"]["ace-step-1.5-turbo-runpod"]
                self.assertEqual(entry["unit"], "inactive")
                self.assertEqual(entry["phase"], "stopped")
                self.assertIsNone(entry["session_id"])
                self.assertIsNone(entry["watchdog_pid"])
                self.assertIsNone(entry["tunnel_pid"])

    def test_real_watchdog_subprocess_detects_dead_tunnel_and_cleans_up_autonomously(self) -> None:
        listen_port = free_port()
        target_port = free_port()
        deletes: list[str] = []

        def handler(method, path, _query, _headers, _body):
            if method == "DELETE" and path == "/v2/pods/pod-auto-wd":
                deletes.append(path)
                return 200, {}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                wd = self._spawn(
                    [
                        sys.executable,
                        str(Path("engine/cloud_ai.py").resolve()),
                        "_watchdog",
                        "ace-step-1.5-turbo-runpod",
                        "--listen-port",
                        str(listen_port),
                        "--target-port",
                        str(target_port),
                        "--idle-stop-minutes",
                        "15",
                        "--poll-interval",
                        "0.05",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                tun, tun_start = self._spawn_sleeper([f"127.0.0.1:{target_port}:127.0.0.1:8085", "pod-auto-wd"])
                wd_start = cloud_ai._proc_starttime(wd.pid)
                self.assertIsNotNone(wd_start)

                save_cloud_status(
                    {
                        "schema": 1,
                        "models": {
                            "ace-step-1.5-turbo-runpod": {
                                "recipe": "ace-step-1.5-turbo-runpod",
                                "name": "ACE-Step 1.5 Turbo",
                                "provider": "runpod",
                                "session_id": "pod-auto-wd",
                                "unit": "active",
                                "phase": "ready",
                                "watchdog_pid": wd.pid,
                                "watchdog_pid_start": int(wd_start),
                                "tunnel_pid": tun.pid,
                                "tunnel_pid_start": tun_start,
                                "internal_port": target_port,
                            }
                        },
                        "providers": {},
                        "last": "ace-step-1.5-turbo-runpod",
                    },
                    sync_bridge=False,
                )

                # Kill the tunnel and DO NOT call reconciler — the real watchdog subprocess must notice within ~0.3s!
                tun.kill()
                tun.wait(timeout=3)

                self.assertTrue(
                    wait_until(lambda: wd.poll() is not None, timeout_s=4.0),
                    "Real watchdog subprocess must exit automatically after its tunnel dies",
                )
                self.assertEqual(deletes, ["/v2/pods/pod-auto-wd"])
                entry = cloud_ai.load_cloud_status()["models"]["ace-step-1.5-turbo-runpod"]
                self.assertEqual(entry["unit"], "inactive")
                self.assertEqual(entry["phase"], "stopped")
                self.assertIsNone(entry["session_id"])

    def test_cmd_usage_merges_single_provider_without_wiping_other_providers(self) -> None:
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

        def handler(method, path, _query, _headers, _body):
            if path == "/v2/billing/balance":
                return 200, {"balanceAmount": 15.0}
            if path == "/v2/pods":
                return 200, {"pods": []}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                rc = cloud_ai.cmd_usage(argparse.Namespace(provider="runpod", json=True))

        self.assertEqual(rc, 0)
        stored = load_cloud_usage()
        self.assertIn("colab", stored)
        self.assertTrue(stored["colab"]["authenticated"])
        self.assertEqual(stored["colab"]["remaining"], 500.0)
        self.assertIn("runpod", stored)
        self.assertEqual(stored["runpod"]["remaining"], 15.0)

    def test_cmd_login_key_stdin_rejects_oauth_provider_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(Path("engine/cloud_ai.py").resolve()), "login", "colab", "--key-stdin"],
            input="ignored\n",
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("Error:", proc.stderr)
        self.assertIn("API key", proc.stderr)

    def test_cmd_use_records_uncertain_session_id_and_never_provisions_second_pod(self) -> None:
        post_count = [0]

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            if method == "POST" and path == "/v2/pods":
                post_count[0] += 1
                return 200, {"id": "pod_billable_42"}
            if method == "GET" and path == "/v2/pods/pod_billable_42":
                return 200, {"id": "pod_billable_42", "status": "ERROR"}
            if method == "DELETE" and path == "/v2/pods/pod_billable_42":
                return 500, {"error": "delete failed"}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                rc = cloud_ai.cmd_use(
                    argparse.Namespace(
                        recipe="inkling-2-mini-runpod",
                        kind=None,
                        provider="runpod",
                        detach=False,
                        idle_stop_minutes=15,
                        wait_for_gpu=60,
                    )
                )

        self.assertEqual(rc, 1)
        self.assertEqual(post_count[0], 1)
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

        mode = ["empty"]

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/pods":
                if mode[0] == "offline":
                    return 503, {"error": "network offline"}
                return 200, {"pods": []}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                # 1. Ordinary Stop MUST preserve pending name token when lookup returns empty.
                ok, _err = cloud_ai._stop_one("inkling-2-mini-runpod", cloud_ai.load_cloud_status())
                self.assertFalse(ok)
                st = cloud_ai.load_cloud_status()
                self.assertEqual(st["models"]["inkling-2-mini-runpod"]["session_id"], token)
                self.assertIn(token, st.get("unconfirmed_sessions") or {})

                # 2. Server error with --confirm-clear MUST STILL preserve (only empty lookup may clear).
                mode[0] = "offline"
                ok_net, _ = cloud_ai._stop_one("inkling-2-mini-runpod", cloud_ai.load_cloud_status(), confirm_clear=True)
                self.assertFalse(ok_net)
                st = cloud_ai.load_cloud_status()
                self.assertEqual(st["models"]["inkling-2-mini-runpod"]["session_id"], token)

                # 3. Explicit --confirm-clear after empty provider lookup resolves and clears both status and unconfirmed_sessions.
                mode[0] = "empty"
                ok_clear, _ = cloud_ai._stop_one("inkling-2-mini-runpod", cloud_ai.load_cloud_status(), confirm_clear=True)
                retry_ok = cloud_ai._retry_unconfirmed_sessions({"inkling-2-mini-runpod"}, confirm_clear=True)
                self.assertTrue(ok_clear)
                self.assertTrue(retry_ok)
                st = cloud_ai.load_cloud_status()
                self.assertIsNone(st["models"]["inkling-2-mini-runpod"]["session_id"])
                self.assertEqual(st["models"]["inkling-2-mini-runpod"]["unit"], "inactive")
                self.assertNotIn(token, st.get("unconfirmed_sessions") or {})

    def test_cmd_use_end_to_end_ephemeral_key_translation_over_real_sshd_and_watchdog(self) -> None:
        _, shared_local_key = ensure_api_key()
        captured_bootstrap = self._root / "e2e_bootstrap.sh"
        seen_backend_auth: list[str] = []

        # 1. Real backend HTTP handler pretending to be the remote inference server on rt_port.
        def backend_handler(_method, _path, _query, headers, _body):
            seen_backend_auth.append(headers.get("authorization", ""))
            return 200, {"id": "e2e-ok"}

        cat = cloud_ai.load_catalog()
        rec_def = cat.recipes["inkling-2-mini-runpod"]
        rt_def = cat.runtimes[str(rec_def["runtime"])]
        rt_port = int(rt_def.get("port", 8888))

        # 2. Real unprivileged OpenSSH server: ForceCommand captures bootstrap stdin without touching /workspace,
        #    while AllowTcpForwarding=yes serves the REAL `ssh -N -L` tunnel!
        rp_drv_setup = RunPodDriver()
        _kpath, pub_text = rp_drv_setup.ensure_ssh_key()
        force_cmd = write_executable(
            self._root / "e2e_force_boot.sh",
            f'#!/usr/bin/env bash\ncat > "{captured_bootstrap}"\necho ok\nexit 0\n',
        )
        sshd_dir = self._root / "e2e_sshd"
        sshd_dir.mkdir(parents=True)
        host_key = sshd_dir / "host_ed25519"
        auth_keys = sshd_dir / "authorized_keys"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(host_key)], check=True)
        auth_keys.write_text(f'command="{force_cmd}" {pub_text}\n', encoding="utf-8")
        auth_keys.chmod(0o600)

        ssh_port = free_port()
        sshd_bin = "/usr/sbin/sshd" if Path("/usr/sbin/sshd").is_file() else "sshd"
        self._spawn(
            [
                sshd_bin,
                "-D",
                "-e",
                "-f",
                "/dev/null",
                "-p",
                str(ssh_port),
                "-o",
                "ListenAddress=127.0.0.1",
                "-h",
                str(host_key),
                "-o",
                f"AuthorizedKeysFile={auth_keys}",
                "-o",
                f"PidFile={sshd_dir / 'sshd.pid'}",
                "-o",
                "UsePAM=no",
                "-o",
                "StrictModes=no",
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "PubkeyAuthentication=yes",
                "-o",
                "AllowTcpForwarding=yes",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.assertTrue(wait_until(lambda: _can_tcp("127.0.0.1", ssh_port), timeout_s=5.0))

        # 3. Real local RunPod API v2 server pointing ssh.direct to our real LocalSSHD!
        deletes: list[str] = []
        user = os.environ.get("USER") or "matias"

        def runpod_handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {
                    "gpus": [
                        {
                            "id": "NVIDIA A40",
                            "name": "A40",
                            "memory": 48,
                            "secure": True,
                            "community": True,
                            "price": {"secure": 0.59, "community": 0.35},
                            "availability": "HIGH",
                        }
                    ]
                }
            if method == "POST" and path == "/v2/pods":
                return 200, {"id": "pod_ephem_1"}
            if method == "GET" and path == "/v2/pods/pod_ephem_1":
                return 200, {
                    "id": "pod_ephem_1",
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "127.0.0.1", "port": ssh_port, "username": user}},
                }
            if method == "DELETE" and path == "/v2/pods/pod_ephem_1":
                deletes.append(path)
                return 200, {}
            if method == "GET" and path == "/v2/billing/balance":
                return 200, {"balanceAmount": 25.0}
            if method == "GET" and path == "/v2/pods":
                return 200, {"pods": []}
            return 404, {}

        with _FixedPortHTTPServer(rt_port, backend_handler):
            with LocalRunPodServer(runpod_handler) as rp_srv:
                with ScopedEnv({"OMARCHY_RUNPOD_API_BASE": rp_srv.base_url, "RUNPOD_API_KEY": "rpa_test"}):
                    rc = cloud_ai.cmd_use(
                        argparse.Namespace(
                            recipe="inkling-2-mini-runpod",
                            kind=None,
                            provider="runpod",
                            detach=False,
                            idle_stop_minutes=15,
                            wait_for_gpu=30,
                        )
                    )
                    try:
                        self.assertEqual(rc, 0)
                        st = cloud_ai.load_cloud_status()["models"]["inkling-2-mini-runpod"]
                        wd_pid = st["watchdog_pid"]
                        tun_pid = st["tunnel_pid"]
                        wd_port = int(st["port"])
                        self.assertTrue(wd_pid and tun_pid)

                        # Extract the ephemeral key sent over real SSH bootstrap.
                        boot_script = captured_bootstrap.read_text(encoding="utf-8")
                        m_key = [
                            ln.split("=", 1)[1].strip().strip("'\"")
                            for ln in boot_script.splitlines()
                            if ln.startswith("export OMARCHY_CLOUD_API_KEY=")
                        ]
                        self.assertEqual(len(m_key), 1)
                        remote_key = m_key[0]
                        self.assertGreaterEqual(len(remote_key), 32)
                        self.assertNotEqual(remote_key, shared_local_key)

                        # Verify real /proc/<wd_pid>/cmdline NEVER exposes either key!
                        wd_cmdline = " ".join(cloud_ai._proc_cmdline(wd_pid))
                        self.assertNotIn(remote_key, wd_cmdline)
                        self.assertNotIn(shared_local_key, wd_cmdline)
                        self.assertIn("--remote-key-stdin", wd_cmdline)

                        # Wait for real watchdog HTTP server, send REAL HTTP request with SHARED LOCAL KEY ->
                        # must traverse real watchdog + real SSH tunnel and arrive with EPHEMERAL REMOTE KEY!
                        self.assertTrue(wait_until(lambda: _can_tcp("127.0.0.1", wd_port), timeout_s=5.0))
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{wd_port}/v1/models",
                            headers={"Authorization": f"Bearer {shared_local_key}"},
                        )
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(body["id"], "e2e-ok")
                        self.assertEqual(seen_backend_auth, [f"Bearer {remote_key}"])
                    finally:
                        ok_stop, _ = cloud_ai._stop_one("inkling-2-mini-runpod", cloud_ai.load_cloud_status())
                        self.assertTrue(ok_stop)
                        self.assertEqual(deletes, ["/v2/pods/pod_ephem_1"])


class _FixedPortHTTPServer(LocalRunPodServer):
    def __init__(self, port: int, handler) -> None:
        super().__init__(handler)
        self._fixed_port = port

    def start(self) -> "_FixedPortHTTPServer":
        import http.server
        import threading
        import urllib.parse

        srv_self = self

        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                code, payload = srv_self._handler("GET", parsed.path, {}, hdrs, None)
                out = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)

        class _S(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        httpd = _S(("127.0.0.1", self._fixed_port), _H)
        self._httpd = httpd
        self.base_url = f"http://127.0.0.1:{self._fixed_port}"
        self._thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self


def _can_tcp(host: str, port: int) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


if __name__ == "__main__":
    unittest.main()
