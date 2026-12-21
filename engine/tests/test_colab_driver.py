"""Zero-mock tests for ColabDriver using real executable CLI stubs and real OpenSSH."""

from __future__ import annotations

import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from engine.providers.base import DriverError, SessionHandle
from engine.providers.colab import (
    ColabDriver,
    is_transient_colab_error,
    parse_colab_usage_output,
    parse_eligible_gpus_from_log,
    summarize_colab_error,
)
from engine.tests.helpers import (
    LocalSSHD,
    ScopedEnv,
    free_port,
    wait_until,
    write_executable,
    xdg_env,
)


class TestColabDriver(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._env = ScopedEnv(xdg_env(self._root))
        self._env.__enter__()

    def tearDown(self) -> None:
        self._env.__exit__(None, None, None)
        self._tmp.cleanup()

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

        unprefixed = "A new version is available: 0.8.1\nAvailable: 0.8.1\nCompute units balance: 184.50 CU\n"
        snap2 = parse_colab_usage_output(unprefixed, "")
        self.assertAlmostEqual(snap2.remaining or 0.0, 184.50)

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

        timeout_msg = "Command timed out: /home/u/.local/bin/colab new -s omarchy-flux-1796044039 --gpu A100"
        self.assertIn("timed out", summarize_colab_error(timeout_msg, "A100").lower())

    def test_parse_eligible_gpus_from_log(self) -> None:
        log = 'Response Body: )]}\'\n{"currentBalance":600, "eligibleGpus":["G4", "A100", "L4", "T4"], "ineligibleGpus":["H100"]}\n'
        self.assertEqual(parse_eligible_gpus_from_log(log), ["G4", "A100", "L4", "T4"])

    def test_provision_retries_on_503(self) -> None:
        calls_file = self._root / "calls.log"
        stub = write_executable(
            self._root / "bin" / "colab",
            f"#!/usr/bin/env bash\n"
            f'echo "$*" >> "{calls_file}"\n'
            f'n=$(wc -l < "{calls_file}")\n'
            f'if [ "$n" -eq 1 ]; then echo "503 Service Unavailable" >&2; exit 1; fi\n'
            f'echo "[colab] Session READY."\n'
            f"exit 0\n",
        )
        driver = ColabDriver(cli_bin=str(stub), retry_delays=(0.02, 0.02), log_dir=self._root / "logs")
        handle = driver.provision("G4", "glm-5.3-flash-colab-g4")
        self.assertTrue(handle.session_id.startswith("omarchy-glm-5.3-flash-colab-g4-"))
        lines = calls_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("--gpu G4", lines[0])

    def test_ensure_installed_migrates_to_hash_pinned_venv_ignoring_path_colab(self) -> None:
        venv_dir = self._root / "colab-venv"
        lockfile = self._root / "colab-cli.requirements.txt"
        lockfile.write_text("google-colab-cli==0.8.0 --hash=sha256:deadbeef\n", encoding="utf-8")

        uv_log = self._root / "uv_calls.log"
        fake_bin = self._root / "fake_path"
        # Put an unpinned `colab` on PATH alongside a stub `uv` to verify default resolution ignores PATH `colab`.
        write_executable(fake_bin / "colab", "#!/usr/bin/env bash\nexit 0\n")
        write_executable(
            fake_bin / "uv",
            f"#!/usr/bin/env bash\n"
            f'echo "$*" >> "{uv_log}"\n'
            f'if [ "$1" = "pip" ]; then\n'
            f'  mkdir -p "{venv_dir}/bin"\n'
            f'  printf "#!/usr/bin/env bash\\nexit 0\\n" > "{venv_dir}/bin/colab"\n'
            f'  chmod +x "{venv_dir}/bin/colab"\n'
            f"fi\n"
            f"exit 0\n",
        )

        with ScopedEnv({"OMARCHY_COLAB_BIN": "", "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}):
            driver = ColabDriver(venv_dir=venv_dir, lockfile_path=lockfile)
            self.assertIsNone(driver._resolve_cli())
            binary = driver.ensure_installed()
            self.assertEqual(binary, str(venv_dir / "bin" / "colab"))
            self.assertEqual(driver._resolve_cli(), str(venv_dir / "bin" / "colab"))
            self.assertTrue((venv_dir / ".lockfile.sha256").is_file())

        uv_calls = uv_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(uv_calls), 2)
        self.assertIn("--require-hashes", uv_calls[1])
        self.assertIn("--no-deps", uv_calls[1])
        self.assertIn(str(lockfile), uv_calls[1])

    def test_explicit_cli_opt_in_via_env_is_honored(self) -> None:
        stub = write_executable(self._root / "optin-colab", "#!/usr/bin/env bash\nexit 0\n")
        with ScopedEnv({"OMARCHY_COLAB_BIN": str(stub)}):
            driver = ColabDriver()
            self.assertEqual(driver._resolve_cli(), str(stub))
            self.assertEqual(driver.ensure_installed(), str(stub))

    def test_ensure_installed_aborts_if_cleanup_fails(self) -> None:
        parent = self._root / "locked_parent"
        venv_dir = parent / "colab-venv-stale"
        (venv_dir / "bin").mkdir(parents=True)
        (venv_dir / "bin" / "stale").write_text("x", encoding="utf-8")
        lockfile = self._root / "colab-cli.requirements.txt"
        lockfile.write_text("google-colab-cli==0.8.0 --hash=sha256:deadbeef\n", encoding="utf-8")

        uv_log = self._root / "uv_should_not_run.log"
        fake_bin = self._root / "fake_path2"
        write_executable(fake_bin / "uv", f'#!/usr/bin/env bash\necho "$*" >> "{uv_log}"\nexit 0\n')

        # Real filesystem read-only permissions force shutil.rmtree to raise real PermissionError.
        venv_dir.chmod(0o500)
        parent.chmod(0o500)
        try:
            with ScopedEnv({"OMARCHY_COLAB_BIN": "", "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}):
                driver = ColabDriver(venv_dir=venv_dir, lockfile_path=lockfile)
                with self.assertRaises(DriverError):
                    driver.ensure_installed()
            self.assertFalse(uv_log.exists())
            self.assertFalse((venv_dir / ".lockfile.sha256").exists())
        finally:
            parent.chmod(0o700)
            venv_dir.chmod(0o700)

    def test_bootstrap_backs_off_on_ssh_429_and_completes_over_real_sshd(self) -> None:
        capture_file = self._root / "colab_bootstrap_captured.sh"
        force_cmd = write_executable(
            self._root / "force_colab_capture.sh",
            f'#!/usr/bin/env bash\ncat > "{capture_file}"\necho "ace-server ready"\nexit 0\n',
        )

        # Generate the real ColabDriver dedicated ed25519 key via real ssh-keygen.
        fake_colab = write_executable(self._root / "bin" / "colab", "#!/usr/bin/env bash\nexit 0\n")
        driver = ColabDriver(
            cli_bin=str(fake_colab),
            log_dir=self._root / "logs",
            bootstrap_429_delays=(0.05, 0.05, 0.05),
        )
        key_path = driver.ensure_ssh_key()
        pub_text = Path(str(key_path) + ".pub").read_text(encoding="utf-8").strip()

        # Spin up a real unprivileged OpenSSH server that captures stdin from the real ssh client.
        sshd_dir = self._root / "colab_sshd"
        sshd_dir.mkdir(parents=True)
        host_key = sshd_dir / "host_ed25519"
        auth_keys = sshd_dir / "authorized_keys"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(host_key)], check=True)
        auth_keys.write_text(f'command="{force_cmd}" {pub_text}\n', encoding="utf-8")
        auth_keys.chmod(0o600)

        ssh_port = free_port()
        sshd_bin = "/usr/sbin/sshd" if Path("/usr/sbin/sshd").is_file() else "sshd"
        sshd = subprocess.Popen(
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
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Real `ssh` wrapper in PATH: fails attempts 1 & 2 with Broken pipe / HTTP 429,
        # then on attempt 3 execs real `/usr/bin/ssh` to our real LocalSSHD!
        attempts_file = self._root / "ssh_attempts.log"
        ssh_shim_dir = self._root / "ssh_shim"
        real_ssh = "/usr/bin/ssh" if Path("/usr/bin/ssh").is_file() else "ssh"
        user = os.environ.get("USER") or "matias"
        write_executable(
            ssh_shim_dir / "ssh",
            f"#!/usr/bin/env bash\n"
            f'echo x >> "{attempts_file}"\n'
            f'n=$(wc -l < "{attempts_file}")\n'
            f'if [ "$n" -eq 1 ]; then echo "client_loop: send disconnect: Broken pipe" >&2; exit 255; fi\n'
            f'if [ "$n" -eq 2 ]; then echo "[colab] Already-active SSH session (HTTP 429): another colab ssh is connected." >&2; exit 255; fi\n'
            f'exec "{real_ssh}" -F /dev/null -i "{key_path}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o IdentitiesOnly=yes -o BatchMode=yes -p {ssh_port} "{user}@127.0.0.1" bash\n',
        )

        try:
            self.assertTrue(
                wait_until(
                    lambda: _can_tcp("127.0.0.1", ssh_port),
                    timeout_s=5.0,
                )
            )
            session = SessionHandle(
                provider="colab",
                session_id="omarchy-ace-123",
                recipe_id="ace-step-1.5-turbo-colab",
                gpu="A100",
                remote_port=8085,
                local_port=8085,
                log_path=str(self._root / "logs" / "ace.log"),
            )
            runtime = {"id": "acestep-x86-cuda", "port": 8085, "bootstrap_script": "echo ok"}
            recipe = {"artifacts": [], "server": {}}
            t0 = time.monotonic()
            with ScopedEnv({"PATH": f"{ssh_shim_dir}:{os.environ.get('PATH', '')}"}):
                driver.bootstrap(session, runtime, recipe, api_key="test-key")
            elapsed = time.monotonic() - t0
        finally:
            sshd.terminate()
            sshd.wait(timeout=5)

        self.assertEqual(len(attempts_file.read_text(encoding="utf-8").splitlines()), 3)
        self.assertGreaterEqual(elapsed, 0.09)
        captured = capture_file.read_text(encoding="utf-8")
        self.assertIn("/content/omarchy-cloud/remote-watchdog.sh", captured)
        self.assertIn("ClientAliveInterval 15", captured)
        self.assertIn("/unassign", captured)

    def test_provision_typed_capacity_and_uncertain_timeout_handling(self) -> None:
        # 1. Transient 503 sets capacity=True.
        stub_503 = write_executable(
            self._root / "colab_503",
            "#!/usr/bin/env bash\necho '503 Service Unavailable' >&2\nexit 1\n",
        )
        drv = ColabDriver(cli_bin=str(stub_503), retry_delays=(), log_dir=self._root / "logs")
        with self.assertRaises(DriverError) as ctx:
            drv.provision("L4", "ace-step")
        self.assertTrue(ctx.exception.capacity)
        self.assertIsNone(ctx.exception.uncertain_session_id)

        # 2. Permanent 412 sets capacity=False.
        stub_412 = write_executable(
            self._root / "colab_412",
            "#!/usr/bin/env bash\necho 'HTTP 412 session limit reached' >&2\nexit 1\n",
        )
        drv = ColabDriver(cli_bin=str(stub_412), retry_delays=(), log_dir=self._root / "logs")
        with self.assertRaises(DriverError) as ctx:
            drv.provision("L4", "ace-step")
        self.assertFalse(ctx.exception.capacity)

        # 3. Real subprocess timeout with confirmed `colab stop` clears uncertain_session_id.
        stop_log = self._root / "stop_ok.log"
        stub_timeout_stop_ok = write_executable(
            self._root / "colab_timeout_ok",
            f"#!/usr/bin/env bash\n"
            f'if [ "$1" = "new" ]; then sleep 2; exit 0; fi\n'
            f'if [ "$1" = "stop" ]; then echo "$*" >> "{stop_log}"; exit 0; fi\n'
            f"exit 0\n",
        )
        drv = ColabDriver(
            cli_bin=str(stub_timeout_stop_ok),
            retry_delays=(),
            log_dir=self._root / "logs",
            provision_timeout_s=0.15,
        )
        with self.assertRaises(DriverError) as ctx:
            drv.provision("L4", "ace-step")
        self.assertTrue(stop_log.is_file())
        self.assertEqual(len(stop_log.read_text(encoding="utf-8").splitlines()), 1)
        self.assertFalse(ctx.exception.capacity)
        self.assertIsNone(ctx.exception.uncertain_session_id)

        # 4. Real subprocess timeout with failing `colab stop` retains uncertain_session_id.
        stub_timeout_stop_fail = write_executable(
            self._root / "colab_timeout_fail",
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "new" ]; then sleep 2; exit 0; fi\n'
            'if [ "$1" = "stop" ]; then echo "offline" >&2; exit 1; fi\n'
            "exit 1\n",
        )
        drv = ColabDriver(
            cli_bin=str(stub_timeout_stop_fail),
            retry_delays=(),
            log_dir=self._root / "logs",
            provision_timeout_s=0.15,
        )
        with self.assertRaises(DriverError) as ctx:
            drv.provision("L4", "ace-step")
        self.assertFalse(ctx.exception.capacity)
        self.assertTrue(str(ctx.exception.uncertain_session_id or "").startswith("omarchy-ace-step-"))

    def test_provision_should_cancel_stops_during_backoff_in_both_retry_branches(self) -> None:
        # Branch A: transient 503 backoff interrupted by should_cancel.
        calls_a = self._root / "cancel_a.log"
        stub_a = write_executable(
            self._root / "colab_cancel_a",
            f'#!/usr/bin/env bash\necho "$*" >> "{calls_a}"\necho "503 Service Unavailable" >&2\nexit 1\n',
        )
        drv_a = ColabDriver(cli_bin=str(stub_a), retry_delays=(0.5, 0.5), log_dir=self._root / "logs")
        with self.assertRaises(DriverError) as ctx:
            drv_a.provision("L4", "ace-step", should_cancel=lambda: calls_a.is_file())
        self.assertEqual(len(calls_a.read_text(encoding="utf-8").splitlines()), 1)
        self.assertTrue(ctx.exception.cancelled)
        self.assertFalse(ctx.exception.capacity)

        # Branch B: real timeout backoff interrupted by should_cancel invokes `colab stop`.
        calls_b = self._root / "cancel_b.log"
        stops_b = self._root / "cancel_b_stop.log"
        stub_b = write_executable(
            self._root / "colab_cancel_b",
            f"#!/usr/bin/env bash\n"
            f'if [ "$1" = "new" ]; then echo "$*" >> "{calls_b}"; sleep 2; exit 0; fi\n'
            f'if [ "$1" = "stop" ]; then echo "$*" >> "{stops_b}"; exit 0; fi\n'
            f"exit 0\n",
        )
        drv_b = ColabDriver(
            cli_bin=str(stub_b),
            retry_delays=(0.5, 0.5),
            log_dir=self._root / "logs",
            provision_timeout_s=0.15,
        )
        with self.assertRaises(DriverError) as ctx:
            drv_b.provision("L4", "ace-step", should_cancel=lambda: calls_b.is_file())
        self.assertEqual(len(calls_b.read_text(encoding="utf-8").splitlines()), 1)
        self.assertEqual(len(stops_b.read_text(encoding="utf-8").splitlines()), 1)
        self.assertTrue(ctx.exception.cancelled)
        self.assertFalse(ctx.exception.capacity)

    def test_remote_watchdog_detects_live_ssh_dash_n_against_real_sshd(self) -> None:
        # Verify the exact pgrep pattern from BOTH colab.py and runpod.py against a REAL local OpenSSH sshd + ssh -N!
        patterns: list[tuple[str, str]] = []
        for rel in ("engine/providers/colab.py", "engine/providers/runpod.py"):
            src = Path(rel).read_text(encoding="utf-8")
            m = re.search(r"pgrep -f '([^']+)'", src)
            self.assertIsNotNone(m, f"Missing sshd pgrep pattern in {rel}")
            patterns.append((rel, m.group(1)))

        with LocalSSHD(self._root / "live_sshd") as sshd:
            # Before any client connects, the master listener alone must NOT match.
            for rel, pat in patterns:
                pg0 = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
                self.assertNotEqual(pg0.returncode, 0, f"{rel} matched idle listener: {pg0.stdout}")

            # Open a real `ssh -N` tunnel (no shell, no PTY, no session channel).
            tun = subprocess.Popen(
                [
                    "ssh",
                    "-F",
                    "/dev/null",
                    "-N",
                    "-i",
                    str(sshd.client_key),
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-o",
                    "UserKnownHostsFile=/dev/null",
                    "-o",
                    "IdentitiesOnly=yes",
                    "-o",
                    "BatchMode=yes",
                    "-p",
                    str(sshd.port),
                    f"{sshd.user}@127.0.0.1",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                for rel, pat in patterns:
                    matched = wait_until(
                        lambda p=pat: subprocess.run(["pgrep", "-f", p], capture_output=True).returncode == 0,
                        timeout_s=3.0,
                    )
                    self.assertTrue(matched, f"{rel} pgrep failed to match live `ssh -N` session")
            finally:
                tun.terminate()
                tun.wait(timeout=5)

            # After `ssh -N` disconnects, pgrep must return non-zero again.
            for rel, pat in patterns:
                cleared = wait_until(
                    lambda p=pat: subprocess.run(["pgrep", "-f", p], capture_output=True).returncode != 0,
                    timeout_s=3.0,
                )
                self.assertTrue(cleared, f"{rel} pgrep still matched after `ssh -N` closed")

    def test_remote_watchdog_detects_suspended_ssh_client_via_proc_io(self) -> None:
        # Both providers must check advancing /proc/<pid>/io rchar bytes so an orphaned
        # half-open sshd left behind by a suspended laptop cannot keep resetting ABSENT=0.
        patterns: list[tuple[str, str]] = []
        for rel in ("engine/providers/colab.py", "engine/providers/runpod.py"):
            src = Path(rel).read_text(encoding="utf-8")
            self.assertIn('/proc/$p/io', src, f"{rel} missing /proc/$p/io liveness check")
            self.assertIn('CUR_RCHAR=$((CUR_RCHAR + val))', src, f"{rel} missing rchar accumulation")
            m = re.search(r"pgrep -f '([^']+)'", src)
            self.assertIsNotNone(m, f"Missing sshd pgrep pattern in {rel}")
            patterns.append((rel, m.group(1)))

        pat = patterns[0][1]

        def sum_sshd_rchar() -> tuple[list[int], int]:
            pg = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
            pids = [int(tok) for tok in pg.stdout.split() if tok.isdigit()]
            total = 0
            for pid in pids:
                io_path = Path(f"/proc/{pid}/io")
                if io_path.is_file():
                    for line in io_path.read_text(encoding="utf-8").splitlines():
                        if line.startswith("rchar:"):
                            total += int(line.split()[1])
                            break
            return pids, total

        with LocalSSHD(self._root / "suspend_sshd") as sshd:
            tun = subprocess.Popen(
                [
                    "ssh",
                    "-F",
                    "/dev/null",
                    "-N",
                    "-i",
                    str(sshd.client_key),
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-o",
                    "UserKnownHostsFile=/dev/null",
                    "-o",
                    "IdentitiesOnly=yes",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ServerAliveInterval=1",
                    "-o",
                    "ServerAliveCountMax=3",
                    "-p",
                    str(sshd.port),
                    f"{sshd.user}@127.0.0.1",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                self.assertTrue(
                    wait_until(lambda: bool(sum_sshd_rchar()[0]), timeout_s=3.0),
                    "live ssh -N child pid not found",
                )
                pids0, r0 = sum_sshd_rchar()
                self.assertTrue(pids0)
                # While active, ServerAliveInterval=1 must advance /proc/<pid>/io rchar.
                self.assertTrue(
                    wait_until(lambda: sum_sshd_rchar()[1] > r0, timeout_s=3.5),
                    f"active ssh -N keepalives did not advance sshd rchar (stuck at {r0})",
                )

                # Simulate laptop suspend (SIGSTOP): sshd stays alive as a half-open orphan,
                # so pgrep alone still returns 0, while rchar stops advancing completely.
                os.kill(tun.pid, signal.SIGSTOP)
                time.sleep(0.3)
                pids_frozen, r_before = sum_sshd_rchar()
                self.assertTrue(pids_frozen, "orphaned sshd worker should still exist while client is suspended")
                time.sleep(1.5)
                pids_after, r_after = sum_sshd_rchar()
                self.assertTrue(pids_after)
                self.assertEqual(
                    r_after,
                    r_before,
                    f"suspended ssh -N must produce zero rchar delta (before={r_before}, after={r_after})",
                )
            finally:
                try:
                    os.kill(tun.pid, signal.SIGCONT)
                except OSError:
                    pass
                tun.terminate()
                tun.wait(timeout=5)

    def test_open_tunnel_exits_when_colab_session_missing_never_auto_creates(self) -> None:
        ssh_invoked = self._root / "ssh_invoked"
        fake_colab = write_executable(
            self._root / "colab_missing",
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "status" ]; then\n'
            '  echo "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)"\n'
            "  echo \"[colab] Session 'omarchy-dead-1' not found.\"\n"
            "  exit 0\n"
            "fi\n"
            f'touch "{ssh_invoked}"\n'
            "exit 0\n",
        )
        drv = ColabDriver(cli_bin=str(fake_colab), log_dir=self._root / "logs", tunnel_wait_timeout_s=5.0)
        sess = SessionHandle(
            provider="colab",
            session_id="omarchy-dead-1",
            gpu="L4",
            recipe_id="qwen3",
            remote_port=8090,
            local_port=18100,
            started_ms=1,
            log_path=str(self._root / "logs" / "qwen3.log"),
        )
        # Uses real ensure_ssh_key() (real ssh-keygen) and real bash tunnel wrapper;
        # open_tunnel must fail fast when the wrapper exits because the session disappeared.
        with self.assertRaises(DriverError) as ctx:
            drv.open_tunnel(sess, remote_port=8090, local_port=free_port())
        self.assertIn("exited early", str(ctx.exception))
        self.assertFalse(ssh_invoked.exists(), "Colab tunnel wrapper must never invoke `colab ssh` on missing session")
        log_text = Path(sess.log_path).read_text(encoding="utf-8")
        self.assertIn("Colab session ended on server", log_text)

    def test_open_tunnel_waits_until_local_forward_is_accepting_connections(self) -> None:
        import os as _os
        import shutil as _shutil
        import signal as _signal
        import socket as _socket

        with LocalSSHD(self._root / "tunnel_sshd") as sshd:
            # Tiny TCP echo listener behind sshd so forwarded port has a real target.
            echo_sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
            echo_sock.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
            echo_sock.bind(("127.0.0.1", 0))
            echo_sock.listen(4)
            remote_port = echo_sock.getsockname()[1]
            tun = None
            try:
                # Fake `colab` whose `status` reports the session active and whose
                # `ssh --proxy-mode` bridges stdio to LocalSSHD via Python socket proxy
                # (simulating a brief 0.3s startup delay before connecting).
                proxy_py = write_executable(
                    self._root / "stdio_proxy.py",
                    "#!/usr/bin/env python3\n"
                    "import os, select, socket, sys, time\n"
                    "time.sleep(0.3)\n"
                    f"s = socket.create_connection(('127.0.0.1', {sshd.port}), timeout=5)\n"
                    "s.setblocking(False)\n"
                    "in_fd, out_fd = sys.stdin.fileno(), sys.stdout.fileno()\n"
                    "os.set_blocking(in_fd, False)\n"
                    "try:\n"
                    "    while True:\n"
                    "        r, _, _ = select.select([s, in_fd], [], [], 5.0)\n"
                    "        if in_fd in r:\n"
                    "            d = os.read(in_fd, 65536)\n"
                    "            if not d: break\n"
                    "            s.sendall(d)\n"
                    "        if s in r:\n"
                    "            d = s.recv(65536)\n"
                    "            if not d: break\n"
                    "            os.write(out_fd, d)\n"
                    "except OSError:\n"
                    "    pass\n"
                    "finally:\n"
                    "    s.close()\n",
                )
                fake_colab = write_executable(
                    self._root / "colab_live_tunnel",
                    "#!/usr/bin/env bash\n"
                    'if [ "$1" = "status" ]; then\n'
                    '  echo "[omarchy-live-1] m-s-abc (GPU L4)"\n'
                    "  exit 0\n"
                    "fi\n"
                    'if [ "$1" = "ssh" ]; then\n'
                    f'  exec "{proxy_py}"\n'
                    "fi\n"
                    "exit 0\n",
                )

                # ColabDriver runs `ssh ... root@colab`; authorize our generated Colab key for sshd.user
                # and verify open_tunnel waits until the port is accepting connections.
                drv = ColabDriver(cli_bin=str(fake_colab), log_dir=self._root / "logs", tunnel_wait_timeout_s=10.0)
                key_path = drv.ensure_ssh_key()
                pub_text = Path(str(key_path) + ".pub").read_text(encoding="utf-8")
                sshd.allow_public_key(pub_text)

                # LocalSSHD runs as current user (not root), so test the wait-loop via a thin ssh wrapper
                # that rewrites `root@colab` -> `{sshd.user}@colab` while running real OpenSSH!
                shim_dir = self._root / "ssh_shim"
                shim_dir.mkdir(exist_ok=True)
                real_ssh = _shutil.which("ssh")
                write_executable(
                    shim_dir / "ssh",
                    "#!/usr/bin/env bash\n"
                    'args=()\n'
                    'for a in "$@"; do\n'
                    f'  if [ "$a" = "root@colab" ]; then args+=("{sshd.user}@colab"); else args+=("$a"); fi\n'
                    "done\n"
                    f'exec "{real_ssh}" "${{args[@]}}"\n',
                )

                local_port = free_port()
                sess = SessionHandle(
                    provider="colab",
                    session_id="omarchy-live-1",
                    gpu="L4",
                    recipe_id="qwen3",
                    remote_port=remote_port,
                    local_port=18100,
                    started_ms=1,
                    log_path=str(self._root / "logs" / "qwen3_live.log"),
                )
                with ScopedEnv({"PATH": f"{shim_dir}:{os.environ.get('PATH', '')}"}):
                    tun = drv.open_tunnel(sess, remote_port=remote_port, local_port=local_port)
                # Immediately after open_tunnel() returns, the local forwarded port MUST already accept TCP!
                self.assertTrue(_can_tcp("127.0.0.1", local_port))
            finally:
                if tun is not None:
                    try:
                        _os.killpg(tun.pid, _signal.SIGTERM)
                    except OSError:
                        pass
                echo_sock.close()

    def test_stop_retries_transient_aborted_wake_error(self) -> None:
        calls = self._root / "stop_calls.log"
        fake_colab = write_executable(
            self._root / "colab_stop_retry",
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "stop" ]; then\n'
            f'  echo "$*" >> "{calls}"\n'
            f'  n=$(wc -l < "{calls}")\n'
            '  if [ "$n" -eq 1 ]; then echo "Aborted." >&2; exit 1; fi\n'
            '  echo "[colab] Session terminated."\n'
            "  exit 0\n"
            "fi\n"
            "exit 0\n",
        )
        drv = ColabDriver(cli_bin=str(fake_colab), log_dir=self._root / "logs", stop_retry_delays=(0.02, 0.02))
        drv.stop("omarchy-z-image-turbo-colab-1")
        self.assertEqual(len(calls.read_text(encoding="utf-8").splitlines()), 2)


def _can_tcp(host: str, port: int) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


if __name__ == "__main__":
    unittest.main()
