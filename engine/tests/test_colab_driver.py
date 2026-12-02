import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_ensure_installed_uses_hash_pinned_lockfile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            venv_dir = Path(tmp) / "colab-venv"
            lockfile = Path(tmp) / "colab-cli.requirements.txt"
            lockfile.write_text("google-colab-cli==0.8.0 --hash=sha256:deadbeef\n", encoding="utf-8")
            driver = ColabDriver(cli_bin="colab-missing-test")
            resolve_seq = [None, str(venv_dir / "bin" / "colab")]
            with (
                mock.patch.object(driver, "_resolve_cli", side_effect=resolve_seq),
                mock.patch.object(driver, "_venv_dir", return_value=venv_dir),
                mock.patch.object(driver, "_lockfile_path", return_value=lockfile),
                mock.patch("shutil.which", side_effect=lambda name: "/usr/bin/uv" if name == "uv" else None),
                mock.patch("subprocess.run", return_value=subprocess.CompletedProcess(["uv"], 0)) as run_mock,
            ):
                binary = driver.ensure_installed()
                self.assertEqual(binary, str(venv_dir / "bin" / "colab"))
                self.assertEqual(run_mock.call_count, 2)
                install_cmd = run_mock.call_args_list[1].args[0]
                self.assertIn("--require-hashes", install_cmd)
                self.assertIn("--no-deps", install_cmd)
                self.assertIn(str(lockfile), install_cmd)

    def test_bootstrap_backs_off_on_ssh_429(self) -> None:
        from engine.providers.base import SessionHandle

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
            self.assertIn("/tmp/omarchy-remote-watchdog.sh", seen_inputs[0])
            self.assertIn("/unassign", seen_inputs[0])


if __name__ == "__main__":
    unittest.main()
