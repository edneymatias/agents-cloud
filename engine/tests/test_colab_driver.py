import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine.providers.base import DriverError
from engine.providers.colab import (
    ColabDriver,
    is_transient_colab_error,
    parse_colab_usage_output,
    parse_eligible_gpus_from_log,
    summarize_colab_error,
)


class TestColabDriver(unittest.TestCase):
    def test_parse_human_usage_output(self) -> None:
        raw = "Current balance: 600.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
        sessions = "SESSION   GPU   STATUS\nomarchy-glm   G4   running\n"
        snap = parse_colab_usage_output(raw, sessions)
        self.assertTrue(snap.authenticated)
        self.assertAlmostEqual(snap.remaining or 0.0, 600.00)
        self.assertAlmostEqual(snap.burn_rate_per_hour or 0.0, 0.00)
        self.assertEqual(len(snap.active_sessions), 1)

    def test_parse_json_usage_output(self) -> None:
        raw = '{"remaining": 150.25, "total": 200, "burn_rate": 10.05}'
        snap = parse_colab_usage_output(raw, "[]")
        self.assertAlmostEqual(snap.remaining or 0.0, 150.25)
        self.assertAlmostEqual(snap.total or 0.0, 200.0)
        self.assertAlmostEqual(snap.burn_rate_per_hour or 0.0, 10.05)

    def test_parse_usage_ignores_cli_update_banner_and_semver(self) -> None:
        banner = (
            "\n"
            "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
            "[colab] Run 'colab update' to update.\n"
            '[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json\n'
            "\n"
        )
        raw = banner + "Current balance: 600.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
        empty_sessions = banner + "[colab] No active sessions found on server.\n"
        snap = parse_colab_usage_output(raw, empty_sessions)
        self.assertTrue(snap.authenticated)
        self.assertAlmostEqual(snap.remaining or 0.0, 600.00)
        self.assertAlmostEqual(snap.burn_rate_per_hour or 0.0, 0.00)
        self.assertEqual(snap.active_sessions, [])

        # Even without `[colab]` prefix, version lines like "available: 0.8.1" must not match as balance.
        unprefixed = "A new version is available: 0.8.1\nAvailable: 0.8.1\nCompute units balance: 184.50 CU\n"
        snap2 = parse_colab_usage_output(unprefixed, "")
        self.assertAlmostEqual(snap2.remaining or 0.0, 184.50)

        # JSON payload after an update banner still parses cleanly.
        banner_json = banner + '{"remaining": 42.5, "burn_rate": 1.5}'
        snap3 = parse_colab_usage_output(banner_json, "[]")
        self.assertAlmostEqual(snap3.remaining or 0.0, 42.5)
        self.assertAlmostEqual(snap3.burn_rate_per_hour or 0.0, 1.5)

    def test_parse_bracketed_sessions_with_banner(self) -> None:
        sessions = (
            "\n"
            "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
            "[colab] Run 'colab update' to update.\n\n"
            "[omarchy-glm-123] m-s-abc123 | Hardware: G4 | Shape: STANDARD | Variant: GPU\n"
        )
        snap = parse_colab_usage_output("Current balance: 590.00 compute units\nUsage rate: 10.00/hr\n", sessions)
        self.assertAlmostEqual(snap.remaining or 0.0, 590.00)
        self.assertEqual(len(snap.active_sessions), 1)
        self.assertEqual(snap.active_sessions[0]["id"], "omarchy-glm-123")
        self.assertEqual(snap.active_sessions[0]["endpoint"], "m-s-abc123")

    def test_transient_503_detection(self) -> None:
        self.assertTrue(is_transient_colab_error("HTTP 503 Service Unavailable"))
        self.assertTrue(is_transient_colab_error("429 Too Many Requests"))
        self.assertFalse(is_transient_colab_error("Invalid credentials"))

    def test_summarize_rich_traceback_to_single_line(self) -> None:
        raw = "╭─── Traceback ───╮\n│ line 238 │\n╰────────────────╯\nColabRequestError: POST assign: Service Unavailable\n"
        summary = summarize_colab_error(raw, "G4")
        self.assertNotIn("\n", summary)
        self.assertIn("503", summary)

        # Epoch timestamps containing "403" must never trigger a false sign-in expired error.
        timeout_msg = "Command timed out: /home/u/.local/bin/colab new -s omarchy-flux-1796044039 --gpu A100"
        self.assertIn("timed out", summarize_colab_error(timeout_msg, "A100").lower())

    def test_parse_eligible_gpus_from_log(self) -> None:
        log = 'Response Body: )]}\'\n{"currentBalance":600, "eligibleGpus":["G4", "A100", "L4", "T4"], "ineligibleGpus":["H100"]}\n'
        self.assertEqual(parse_eligible_gpus_from_log(log), ["G4", "A100", "L4", "T4"])

    def test_provision_retries_on_503(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            driver = ColabDriver(cli_bin="/usr/bin/true", retry_delays=(0, 0), log_dir=Path(tmp))
            responses = [
                subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="503 Service Unavailable"),
                subprocess.CompletedProcess(["colab"], 0, stdout="Session id: colab-sess-42\n", stderr=""),
            ]
            with mock.patch.object(driver, "_run", side_effect=responses) as run_mock:
                handle = driver.provision("G4", "glm-5.3-flash-colab-g4")
                self.assertTrue(handle.session_id.startswith("omarchy-glm-5.3-flash-colab-g4-"))
                self.assertEqual(run_mock.call_count, 2)

    def test_ensure_installed_migrates_to_hash_pinned_venv_ignoring_path_colab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            venv_dir = Path(tmp) / "colab-venv"
            lockfile = Path(tmp) / "colab-cli.requirements.txt"
            lockfile.write_text("google-colab-cli==0.8.0 --hash=sha256:deadbeef\n", encoding="utf-8")

            with mock.patch.dict("os.environ", {"OMARCHY_COLAB_BIN": ""}, clear=False):
                driver = ColabDriver()

            def fake_run(cmd):
                if cmd[1] == "pip":
                    (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
                    (venv_dir / "bin" / "colab").write_text("#!/bin/sh\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            # Even when an unpinned `colab` exists on PATH, default resolution must NOT use it.
            with (
                mock.patch.object(driver, "_venv_dir", return_value=venv_dir),
                mock.patch.object(driver, "_lockfile_path", return_value=lockfile),
                mock.patch("shutil.which", side_effect=lambda name: "/usr/bin/uv" if name == "uv" else "/usr/local/bin/colab"),
                mock.patch("subprocess.run", side_effect=fake_run) as run_mock,
            ):
                self.assertIsNone(driver._resolve_cli())
                binary = driver.ensure_installed()
                self.assertEqual(binary, str(venv_dir / "bin" / "colab"))
                self.assertEqual(driver._resolve_cli(), str(venv_dir / "bin" / "colab"))
                self.assertTrue((venv_dir / ".lockfile.sha256").is_file())
                self.assertEqual(run_mock.call_count, 2)
                install_cmd = run_mock.call_args_list[1].args[0]
                self.assertIn("--require-hashes", install_cmd)
                self.assertIn("--no-deps", install_cmd)
                self.assertIn(str(lockfile), install_cmd)

    def test_explicit_cli_opt_in_via_env_is_honored(self) -> None:
        with mock.patch.dict("os.environ", {"OMARCHY_COLAB_BIN": "/usr/bin/true"}, clear=False):
            driver = ColabDriver()
            self.assertEqual(driver._resolve_cli(), "/usr/bin/true")
            self.assertEqual(driver.ensure_installed(), "/usr/bin/true")

    def test_ensure_installed_aborts_if_cleanup_fails(self) -> None:
        from engine.providers.base import DriverError

        with tempfile.TemporaryDirectory() as tmp:
            venv_dir = Path(tmp) / "colab-venv-stale"
            venv_dir.mkdir(parents=True)
            lockfile = Path(tmp) / "colab-cli.requirements.txt"
            lockfile.write_text("google-colab-cli==0.8.0 --hash=sha256:deadbeef\n", encoding="utf-8")

            with mock.patch.dict("os.environ", {"OMARCHY_COLAB_BIN": ""}, clear=False):
                driver = ColabDriver()

            with (
                mock.patch.object(driver, "_venv_dir", return_value=venv_dir),
                mock.patch.object(driver, "_lockfile_path", return_value=lockfile),
                mock.patch("shutil.rmtree", side_effect=PermissionError("busy")),
                mock.patch("subprocess.run") as run_mock,
            ):
                with self.assertRaises(DriverError):
                    driver.ensure_installed()
                run_mock.assert_not_called()
                self.assertFalse((venv_dir / ".lockfile.sha256").exists())

    def test_bootstrap_backs_off_on_ssh_429(self) -> None:
        from engine.providers.base import DriverError, SessionHandle

        with tempfile.TemporaryDirectory() as tmp:
            driver = ColabDriver(cli_bin="/usr/bin/true", log_dir=Path(tmp))
            session = SessionHandle(
                provider="colab",
                session_id="omarchy-ace-123",
                recipe_id="ace-step-1.5-turbo-colab",
                gpu="A100",
                remote_port=8085,
                local_port=8085,
                log_path=str(Path(tmp) / "ace.log"),
            )
            runtime = {"id": "acestep-x86-cuda", "port": 8085, "bootstrap_script": "echo ok"}
            recipe = {"artifacts": [], "server": {}}
            attempts = [
                (255, "client_loop: send disconnect: Broken pipe\n"),
                (255, "[colab] Already-active SSH session (HTTP 429): another colab ssh is connected.\n"),
                (0, "ace-server ready\n"),
            ]
            call_idx = 0

            seen_inputs: list[str] = []

            def fake_run(_cmd, input=None, stdout=None, stderr=None, text=None, timeout=None):
                nonlocal call_idx
                if input is not None:
                    seen_inputs.append(input)
                rc, msg = attempts[call_idx]
                call_idx += 1
                if stdout is not None:
                    stdout.write(msg)
                    stdout.flush()
                return subprocess.CompletedProcess(["ssh"], rc)

            sleeps: list[int] = []
            with (
                mock.patch.object(driver, "ensure_ssh_key", return_value=Path(tmp) / "id_ed25519"),
                mock.patch("subprocess.run", side_effect=fake_run),
                mock.patch("engine.providers.colab.time.sleep", side_effect=lambda s: sleeps.append(s)),
            ):
                driver.bootstrap(session, runtime, recipe, api_key="test-key")

            self.assertEqual(call_idx, 3)
            self.assertEqual(sleeps, [20, 35])
            self.assertIn("/content/omarchy-cloud/remote-watchdog.sh", seen_inputs[0])
            self.assertIn("ClientAliveInterval 15", seen_inputs[0])
            self.assertIn("/unassign", seen_inputs[0])

    def test_provision_typed_capacity_and_uncertain_timeout_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Transient 503 sets capacity=True.
            drv = ColabDriver(cli_bin="/bin/true", retry_delays=())
            drv.log_dir = Path(tmp) / "logs"
            proc_503 = subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="503 Service Unavailable")
            with mock.patch.object(drv, "is_available", return_value=(True, "")):
                with mock.patch.object(drv, "_run", return_value=proc_503):
                    with self.assertRaises(DriverError) as ctx:
                        drv.provision("L4", "ace-step")
            self.assertTrue(ctx.exception.capacity)
            self.assertIsNone(ctx.exception.uncertain_session_id)

            # 2. Permanent 412 sets capacity=False.
            proc_412 = subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="HTTP 412 session limit reached")
            with mock.patch.object(drv, "is_available", return_value=(True, "")):
                with mock.patch.object(drv, "_run", return_value=proc_412):
                    with self.assertRaises(DriverError) as ctx:
                        drv.provision("L4", "ace-step")
            self.assertFalse(ctx.exception.capacity)

            # 3. Timeout with confirmed stop sets capacity=False and no uncertain_session_id.
            with mock.patch.object(drv, "is_available", return_value=(True, "")):
                with mock.patch.object(drv, "_run", side_effect=DriverError("timed out")):
                    with mock.patch.object(drv, "stop") as m_stop:
                        with self.assertRaises(DriverError) as ctx:
                            drv.provision("L4", "ace-step")
            m_stop.assert_called_once()
            self.assertFalse(ctx.exception.capacity)
            self.assertIsNone(ctx.exception.uncertain_session_id)

            # 4. Timeout with failed stop sets capacity=False and preserves uncertain_session_id.
            with mock.patch.object(drv, "is_available", return_value=(True, "")):
                with mock.patch.object(drv, "_run", side_effect=DriverError("timed out")):
                    with mock.patch.object(drv, "stop", side_effect=DriverError("offline")):
                        with self.assertRaises(DriverError) as ctx:
                            drv.provision("L4", "ace-step")
            self.assertFalse(ctx.exception.capacity)
            self.assertTrue(str(ctx.exception.uncertain_session_id or "").startswith("omarchy-ace-step-"))

    def test_provision_should_cancel_stops_during_backoff_in_both_retry_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Branch A: transient 503 backoff interrupted by should_cancel.
            drv = ColabDriver(cli_bin="/bin/true", retry_delays=(5, 10))
            drv.log_dir = Path(tmp) / "logs"
            calls = 0
            cancel_state = [False]

            def fake_run_503(*_a, **_kw):
                nonlocal calls
                calls += 1
                cancel_state[0] = True
                return subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="503 Service Unavailable")

            with mock.patch.object(drv, "is_available", return_value=(True, "")):
                with mock.patch.object(drv, "_run", side_effect=fake_run_503):
                    with mock.patch("engine.providers.colab.time.sleep"):
                        with self.assertRaises(DriverError) as ctx:
                            drv.provision("L4", "ace-step", should_cancel=lambda: cancel_state[0])
            self.assertEqual(calls, 1)
            self.assertTrue(ctx.exception.cancelled)
            self.assertFalse(ctx.exception.capacity)

            # Branch B: _run raising DriverError (timeout) backoff interrupted by should_cancel.
            calls = 0
            cancel_state = [False]

            def fake_run_timeout(*_a, **_kw):
                nonlocal calls
                calls += 1
                cancel_state[0] = True
                raise DriverError("timed out")

            with mock.patch.object(drv, "is_available", return_value=(True, "")):
                with mock.patch.object(drv, "_run", side_effect=fake_run_timeout):
                    with mock.patch.object(drv, "stop") as m_stop:
                        with mock.patch("engine.providers.colab.time.sleep"):
                            with self.assertRaises(DriverError) as ctx:
                                drv.provision("L4", "ace-step", should_cancel=lambda: cancel_state[0])
            self.assertEqual(calls, 1)
            m_stop.assert_called_once()
            self.assertTrue(ctx.exception.cancelled)
            self.assertFalse(ctx.exception.capacity)

    def test_remote_watchdog_detects_ssh_dash_n_in_both_providers(self) -> None:
        import re

        for rel in ("engine/providers/colab.py", "engine/providers/runpod.py"):
            src = Path(rel).read_text(encoding="utf-8")
            m = re.search(r"pgrep -f '([^']+)'", src)
            self.assertIsNotNone(m, f"Missing sshd pgrep pattern in {rel}")
            pat = m.group(1)
            # Translate POSIX [[:space:]] to Python \s for regex verification.
            py_pat = re.compile(pat.replace("[[:space:]]", r"\s"))
            # Authenticated `ssh -N` (no session channel -> no @notty/@pts) MUST match.
            for should_match in (
                "sshd: root",
                "sshd: root   ",
                "sshd-session: root",
                "sshd: root@notty",
                "sshd-session: root@notty",
                "sshd: root@pts/0",
                "sshd-session: root@pts/12",
            ):
                self.assertTrue(py_pat.search(should_match), f"{rel} failed to match {should_match!r}")
            # Master listener and pre-auth children MUST NOT match.
            for should_not_match in (
                "/usr/sbin/sshd -D",
                "sshd: /usr/sbin/sshd -D [listener] 0 of 10-100 startups",
                "sshd: [accepted]",
                "sshd-session: [accepted]",
                "sshd: root [net]",
                "sshd: root [priv]",
            ):
                self.assertFalse(py_pat.search(should_not_match), f"{rel} falsely matched {should_not_match!r}")

    def test_open_tunnel_exits_when_colab_session_missing_never_auto_creates(self) -> None:
        import os
        import stat
        import time

        from engine.providers.base import SessionHandle

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_colab = tmp_path / "colab"
            ssh_invoked = tmp_path / "ssh_invoked"
            fake_colab.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "$1" = "status" ]; then\n'
                '  echo "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)"\n'
                "  echo \"[colab] Session 'omarchy-dead-1' not found.\"\n"
                "  exit 0\n"
                "fi\n"
                f'touch "{ssh_invoked}"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_colab.chmod(fake_colab.stat().st_mode | stat.S_IXUSR)

            key_path = tmp_path / "id_ed25519"
            key_path.write_text("dummy", encoding="utf-8")

            drv = ColabDriver(cli_bin=str(fake_colab))
            drv.log_dir = tmp_path / "logs"
            sess = SessionHandle(
                provider="colab",
                session_id="omarchy-dead-1",
                gpu="L4",
                recipe_id="qwen3",
                remote_port=8090,
                local_port=18100,
                started_ms=1,
                log_path=str(tmp_path / "logs" / "qwen3.log"),
            )
            with mock.patch.object(drv, "ensure_ssh_key", return_value=key_path):
                tun = drv.open_tunnel(sess, remote_port=8090, local_port=48163)

            # Wait briefly for the wrapper to observe the missing session and exit cleanly.
            deadline = time.monotonic() + 5.0
            exited = False
            while time.monotonic() < deadline:
                try:
                    pid, _status = os.waitpid(tun.pid, os.WNOHANG)
                    if pid == tun.pid:
                        exited = True
                        break
                except ChildProcessError:
                    exited = True
                    break
                time.sleep(0.05)

            self.assertTrue(exited, "Colab tunnel wrapper must exit when session is missing on server")
            self.assertFalse(ssh_invoked.exists(), "Colab tunnel wrapper must never invoke `colab ssh` on missing session")
            log_text = Path(sess.log_path).read_text(encoding="utf-8")
            self.assertIn("Colab session ended on server", log_text)


if __name__ == "__main__":
    unittest.main()
