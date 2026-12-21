"""Zero-mock integration tests for RunPodDriver using real loopback HTTP and real OpenSSH."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
import urllib.request
import unittest
from pathlib import Path

from engine.providers import DRIVERS, get_driver
from engine.providers.base import DriverError, SessionHandle
from engine.providers.runpod import RunPodDriver, key_file_path
from engine.tests.helpers import (
    LocalRunPodServer,
    LocalSSHD,
    ScopedEnv,
    free_port,
    wait_until,
    write_executable,
    xdg_env,
)


class RunPodDriverTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._env = ScopedEnv(xdg_env(self._root))
        self._env.__enter__()

    def tearDown(self) -> None:
        self._env.__exit__(None, None, None)
        self._tmp.cleanup()

    def _driver(self, base_url: str, **kwargs) -> RunPodDriver:
        defaults = dict(
            base_url=base_url,
            timeout_s=2.0,
            poll_interval_s=0.05,
            poll_timeout_s=1.0,
            ssh_ready_timeout_s=0.5,
            create_reconcile_window_s=0.25,
            create_reconcile_interval_s=0.04,
            bootstrap_retry_delays=(0.05, 0.05),
        )
        defaults.update(kwargs)
        return RunPodDriver(**defaults)

    def test_registered_in_drivers(self) -> None:
        self.assertIn("runpod", DRIVERS)
        drv = get_driver("runpod")
        self.assertIsInstance(drv, RunPodDriver)
        self.assertEqual(drv.is_available(), (True, ""))
        self.assertFalse(drv.is_authenticated())

    def test_login_validates_v2_account_and_saves_key_0600(self) -> None:
        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/account":
                return 200, {"id": "usr_123", "email": "dev@example.com"}
            return 404, {"error": "not found"}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url)
            drv.login(api_key="rpa_test_secret_key")

        self.assertEqual(len(srv.requests), 1)
        self.assertEqual(srv.requests[0]["path"], "/v2/account")
        self.assertEqual(srv.requests[0]["headers"].get("authorization"), "Bearer rpa_test_secret_key")

        kpath = key_file_path()
        self.assertTrue(kpath.is_file())
        self.assertEqual(stat.S_IMODE(kpath.stat().st_mode), 0o600)
        self.assertTrue(drv.is_authenticated())

    def test_usage_parses_v2_balance_and_active_pods(self) -> None:
        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/billing/balance":
                return 200, {"balanceAmount": 14.75, "billingMode": "PREPAID"}
            if method == "GET" and path == "/v2/pods":
                return 200, {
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
            return 404, {"error": f"unexpected {method} {path}"}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")
            snap = drv.usage()

        self.assertTrue(snap.authenticated)
        self.assertEqual(snap.unit, "USD")
        self.assertAlmostEqual(snap.remaining or 0.0, 14.75)
        self.assertAlmostEqual(snap.burn_rate_per_hour or 0.0, 0.69)
        self.assertEqual(len(snap.active_sessions), 1)
        self.assertEqual(snap.active_sessions[0]["gpu"], "NVIDIA L40S")

    def test_list_gpus_and_check_availability(self) -> None:
        payload = {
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

        with LocalRunPodServer(lambda *_a: (200, payload)) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")
            gpus = drv.list_gpus()
            self.assertEqual(len(gpus), 2)
            self.assertEqual(gpus[0]["display_name"], "RTX 4090")
            self.assertEqual(gpus[1]["display_name"], "L4")
            self.assertTrue(drv.check_availability("L4"))
            self.assertFalse(drv.check_availability("RTX 4090"))

    def test_missing_account_id_raises_driver_error(self) -> None:
        with LocalRunPodServer(lambda *_a: (200, {})) as srv:
            drv = self._driver(srv.base_url)
            with self.assertRaises(DriverError):
                drv.login(api_key="bad_key")

    def test_provision_secure_first_with_community_fallback_and_never_sends_api_key(self) -> None:
        # Open a real local TCP listener so RunPodDriver's real socket.create_connection succeeds.
        tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp_srv.bind(("127.0.0.1", 0))
        tcp_srv.listen(4)
        ssh_port = int(tcp_srv.getsockname()[1])

        post_bodies: list[dict] = []

        def handler(method, path, _query, _headers, body):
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
                            "availability": "MEDIUM",
                        }
                    ]
                }
            if method == "POST" and path == "/v2/pods":
                post_bodies.append(body)
                if body["cloud"] == "SECURE":
                    return 400, {
                        "detail": "There are no longer any instances available with the requested specifications. Please refresh and try again.",
                        "status": 400,
                        "title": "Bad Request",
                    }
                return 200, {"id": "pod_abc123", "status": "PROVISIONING"}
            if method == "GET" and path == "/v2/pods/pod_abc123":
                return 200, {
                    "id": "pod_abc123",
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "127.0.0.1", "port": ssh_port, "username": "root"}},
                }
            return 404, {"error": f"unexpected {method} {path}"}

        try:
            with LocalRunPodServer(handler) as srv:
                drv = self._driver(srv.base_url)
                drv._save_api_key("rpa_super_secret")
                session = drv.provision("A40", "inkling-2-mini-runpod")
        finally:
            tcp_srv.close()

        self.assertEqual(len(post_bodies), 2)
        self.assertEqual([b["cloud"] for b in post_bodies], ["SECURE", "COMMUNITY"])
        for body in post_bodies:
            self.assertEqual(body["gpu"], {"id": "NVIDIA A40", "count": 1})
            self.assertIn("PUBLIC_KEY", body["env"])
            self.assertTrue(body["env"]["PUBLIC_KEY"].startswith("ssh-ed25519 "))
            self.assertNotIn("RUNPOD_API_KEY", body["env"])
            self.assertNotIn("rpa_super_secret", json.dumps(body))
        self.assertEqual(session.session_id, "pod_abc123")
        self.assertEqual(session.meta["ssh_host"], "127.0.0.1")
        self.assertEqual(session.meta["ssh_port"], ssh_port)
        self.assertEqual(session.meta["cloud"], "COMMUNITY")
        self.assertAlmostEqual(session.meta["cost_rate"], 0.35)

    def test_provision_partial_failure_cleans_up_pod_and_marks_uncertain_on_stop_error(self) -> None:
        delete_calls: list[str] = []

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            if method == "POST" and path == "/v2/pods":
                return 200, {"id": "pod_leak_test"}
            if method == "GET" and path == "/v2/pods/pod_leak_test":
                return 200, {"id": "pod_leak_test", "status": "ERROR"}
            if method == "DELETE" and path == "/v2/pods/pod_leak_test":
                delete_calls.append(path)
                return 500, {"message": "boom"}
            return 404, {"error": f"unexpected {method} {path}"}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")
            with self.assertRaises(DriverError) as ctx:
                drv.provision("NVIDIA A40", "inkling-2-mini-runpod")

        self.assertEqual(len(delete_calls), 1)
        self.assertEqual(getattr(ctx.exception, "uncertain_session_id", None), "pod_leak_test")

    def test_bootstrap_over_real_sshd_and_retries_ssh_255(self) -> None:
        # Capture the exact script sent over real OpenSSH using a real ForceCommand script in LocalSSHD.
        capture_file = self._root / "captured_bootstrap.sh"
        attempts_file = self._root / "attempts.txt"
        force_cmd = write_executable(
            self._root / "force_capture.sh",
            f"#!/usr/bin/env bash\n"
            f'cat > "{capture_file}"\n'
            f'echo x >> "{attempts_file}"\n'
            f'count=$(wc -l < "{attempts_file}")\n'
            f'if [ "$count" -eq 1 ]; then exit 255; fi\n'
            f"echo ok\n"
            f"exit 0\n",
        )

        drv = self._driver("http://127.0.0.1:1")
        drv._save_api_key("rpa_valid")
        _key_path, pub_text = drv.ensure_ssh_key()

        sshd_dir = self._root / "sshd_boot"
        sshd_dir.mkdir(parents=True, exist_ok=True)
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
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertTrue(
                wait_until(
                    lambda: _can_tcp("127.0.0.1", ssh_port),
                    timeout_s=5.0,
                ),
                "sshd did not start",
            )
            session = SessionHandle(
                provider="runpod",
                session_id="pod_boot",
                gpu="A40",
                recipe_id="inkling-2-mini-runpod",
                remote_port=0,
                local_port=0,
                started_ms=0,
                log_path=str(drv.log_dir / "inkling-2-mini-runpod.log"),
                meta={
                    "ssh_host": "127.0.0.1",
                    "ssh_port": ssh_port,
                    "ssh_user": os.environ.get("USER") or "matias",
                },
            )
            drv.bootstrap(
                session,
                runtime={"id": "tensorfold-x86-cuda", "port": 18100, "bootstrap_script": "echo ok"},
                recipe={"artifacts": [], "server": {"args": ["--ctx", "131072"]}},
                api_key="local_tok_123",
            )
        finally:
            sshd.terminate()
            sshd.wait(timeout=5)

        self.assertEqual(len(attempts_file.read_text(encoding="utf-8").splitlines()), 2)
        script = capture_file.read_text(encoding="utf-8")
        self.assertIn("export OMARCHY_CLOUD_WORK_DIR=/workspace/omarchy-cloud", script)
        self.assertIn("export OMARCHY_CLOUD_IDLE_STOP_SECONDS=900", script)
        self.assertIn("ClientAliveInterval 15", script)
        self.assertIn("ClientAliveCountMax 4", script)
        self.assertIn("/workspace/omarchy-cloud/remote-watchdog.sh", script)
        self.assertIn("runpodctl remove pod", script)
        self.assertIn("^sshd(-session)?:[[:space:]]+[a-zA-Z0-9._-]+(@(notty|pts)|[[:space:]]*$)", script)
        self.assertNotIn("rpa_valid", script)

    def test_bootstrap_cancels_promptly_over_real_sshd(self) -> None:
        started_flag = self._root / "boot_started"
        force_hang = write_executable(
            self._root / "force_hang.sh",
            f'#!/usr/bin/env bash\ntouch "{started_flag}"\nsleep 30\n',
        )
        drv = self._driver("http://127.0.0.1:1")
        drv._save_api_key("rpa_valid")
        _key_path, pub_text = drv.ensure_ssh_key()

        sshd_dir = self._root / "sshd_cancel"
        sshd_dir.mkdir(parents=True)
        host_key = sshd_dir / "host_ed25519"
        auth_keys = sshd_dir / "authorized_keys"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(host_key)], check=True)
        auth_keys.write_text(f'command="{force_hang}" {pub_text}\n', encoding="utf-8")
        auth_keys.chmod(0o600)

        ssh_port = free_port()
        sshd_bin = "/usr/sbin/sshd" if Path("/usr/sbin/sshd").is_file() else "sshd"
        sshd = subprocess.Popen(
            [
                sshd_bin, "-D", "-e", "-f", "/dev/null",
                "-p", str(ssh_port),
                "-o", "ListenAddress=127.0.0.1",
                "-h", str(host_key),
                "-o", f"AuthorizedKeysFile={auth_keys}",
                "-o", f"PidFile={sshd_dir / 'sshd.pid'}",
                "-o", "UsePAM=no",
                "-o", "StrictModes=no",
                "-o", "PasswordAuthentication=no",
                "-o", "PubkeyAuthentication=yes",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            self.assertTrue(wait_until(lambda: _can_tcp("127.0.0.1", ssh_port), timeout_s=5.0))
            session = SessionHandle(
                provider="runpod",
                session_id="pod_cancel_boot",
                gpu="A40",
                recipe_id="ace-step-1.5-turbo-runpod",
                remote_port=8085,
                local_port=8085,
                started_ms=0,
                log_path=str(drv.log_dir / "ace-step-cancel.log"),
                meta={
                    "ssh_host": "127.0.0.1",
                    "ssh_port": ssh_port,
                    "ssh_user": os.environ.get("USER") or "matias",
                },
            )
            t0 = time.monotonic()
            with self.assertRaises(DriverError) as ctx:
                drv.bootstrap(
                    session,
                    runtime={"id": "acestep-x86-cuda", "port": 8085, "bootstrap_script": "echo hi"},
                    recipe={"artifacts": [], "server": {}},
                    api_key="ephem_key",
                    should_cancel=lambda: started_flag.is_file(),
                )
            elapsed = time.monotonic() - t0
            self.assertTrue(ctx.exception.cancelled)
            self.assertLess(elapsed, 4.0)
        finally:
            sshd.terminate()
            sshd.wait(timeout=5)

    def test_open_tunnel_forwards_real_http_over_real_sshd_and_remote_watchdog_detects_ssh_n(self) -> None:
        # 1. Start a real backend HTTP server pretending to be the remote GPU inference server.
        with LocalRunPodServer(lambda m, p, *_a: (200, {"ok": True, "path": p, "method": m})) as backend:
            backend_port = int(backend.base_url.rsplit(":", 1)[1])

            # 2. Start a real local OpenSSH server and authorize RunPodDriver's real dedicated ed25519 key.
            with LocalSSHD(self._root / "sshd_tun") as sshd:
                drv = self._driver("http://127.0.0.1:1")
                drv._save_api_key("rpa_valid")
                _key_path, pub_text = drv.ensure_ssh_key()
                sshd.allow_public_key(pub_text)

                local_tun_port = free_port()
                session = SessionHandle(
                    provider="runpod",
                    session_id="pod_tun",
                    gpu="A40",
                    recipe_id="inkling-2-mini-runpod",
                    remote_port=backend_port,
                    local_port=0,
                    started_ms=0,
                    log_path=str(drv.log_dir / "inkling-2-mini-runpod.log"),
                    meta={"ssh_host": "127.0.0.1", "ssh_port": sshd.port, "ssh_user": sshd.user},
                )

                tun = drv.open_tunnel(session, remote_port=backend_port, local_port=local_tun_port)
                try:
                    # 3. Real HTTP request must traverse real `ssh -N -L` -> real `sshd` -> real backend.
                    with urllib.request.urlopen(f"http://127.0.0.1:{local_tun_port}/health", timeout=5) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(data["ok"])
                    self.assertEqual(data["path"], "/health")

                    # 4. Extract the exact pgrep pattern from runpod.py and verify it matches the LIVE ssh -N sshd worker!
                    rp_src = Path("engine/providers/runpod.py").read_text(encoding="utf-8")
                    pat = re.search(r"pgrep -f '([^']+)'", rp_src).group(1)
                    pg_connected = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
                    self.assertEqual(pg_connected.returncode, 0, "remote-watchdog pgrep MUST match live ssh -N session")
                finally:
                    os.kill(tun.pid, signal.SIGTERM)
                    wait_until(lambda: not _pid_alive(tun.pid), timeout_s=5.0)

                # 5. Once ssh -N closes, pgrep MUST stop matching (listener process alone must NOT match).
                self.assertTrue(
                    wait_until(
                        lambda: subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode != 0,
                        timeout_s=3.0,
                    ),
                    "remote-watchdog pgrep must not match after ssh -N disconnects",
                )

    def test_stop_confirmed_on_2xx_and_404_raises_on_500(self) -> None:
        def handler(method, path, _query, _headers, _body):
            if method == "DELETE" and path == "/v2/pods/pod_ok":
                return 200, {}
            if method == "DELETE" and path == "/v2/pods/pod_gone":
                return 404, {"error": "not found"}
            if method == "DELETE" and path == "/v2/pods/pod_err":
                return 500, {"error": "fail"}
            return 400, {"error": "unexpected"}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")
            drv.stop("pod_ok")
            drv.stop("pod_gone")
            with self.assertRaises(DriverError):
                drv.stop("pod_err")

        self.assertEqual([r["method"] for r in srv.requests], ["DELETE", "DELETE", "DELETE"])

    def test_provision_capacity_vs_permanent_errors_and_unknown_gpu(self) -> None:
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

        mode = ["unknown"]
        posts: list[dict] = []

        def handler(method, path, _query, _headers, body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, catalog
            if method == "POST" and path == "/v2/pods":
                posts.append(body)
                if mode[0] == "low_balance":
                    return 400, {"detail": "Insufficient balance to create pod"}
                if mode[0] == "oos":
                    return 400, {
                        "detail": "There are no longer any instances available with the requested specifications. Please refresh and try again.",
                        "status": 400,
                        "title": "Bad Request",
                    }
            return 500, {"error": f"unexpected {method} {path}"}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")

            # 1. Unknown GPU fails before any POST /v2/pods.
            with self.assertRaises(DriverError) as ctx:
                drv.provision("NVIDIA NonExistent 9999", "inkling-2-mini-runpod")
            self.assertFalse(ctx.exception.capacity)
            self.assertEqual(posts, [])

            # 2. HTTP 400 "Insufficient balance" fails immediately with capacity=False (never falls back to SECURE).
            mode[0] = "low_balance"
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod")
            self.assertFalse(ctx.exception.capacity)
            self.assertIn("Insufficient balance", str(ctx.exception))
            self.assertEqual(len(posts), 1)

            # 3. Real RunPod v2 out-of-stock HTTP 400 on both tiers raises capacity=True (SECURE first, then COMMUNITY).
            posts.clear()
            mode[0] = "oos"
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod")
            self.assertTrue(ctx.exception.capacity)
            self.assertEqual([p["cloud"] for p in posts], ["SECURE", "COMMUNITY"])

    def test_ambiguous_create_reconciles_by_name_and_never_duplicates(self) -> None:
        tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp_srv.bind(("127.0.0.1", 0))
        tcp_srv.listen(4)
        ssh_port = int(tcp_srv.getsockname()[1])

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

        scenario = ["adopt_second"]
        post_names: list[str] = []
        list_calls = [0]

        def handler(method, path, _query, _headers, body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, catalog
            if method == "POST" and path == "/v2/pods":
                post_names.append(body["name"])
                if scenario[0] in ("adopt_second", "never_found"):
                    # Trigger a real socket timeout on the client (timeout_s=0.15).
                    time.sleep(0.35)
                    return 200, {"id": "too_late"}
                if scenario[0] == "no_id":
                    return 200, {"status": "PROVISIONING"}
            if method == "GET" and path == "/v2/pods":
                list_calls[0] += 1
                if scenario[0] == "adopt_second":
                    if list_calls[0] == 1:
                        return 200, {"pods": []}
                    return 200, {"pods": [{"id": "pod_adopted_1", "name": post_names[0], "status": "RUNNING"}]}
                if scenario[0] == "never_found":
                    return 200, {"pods": []}
                if scenario[0] == "no_id":
                    return 503, {"error": "down"}
            if method == "GET" and path == "/v2/pods/pod_adopted_1":
                return 200, {
                    "id": "pod_adopted_1",
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "127.0.0.1", "port": ssh_port, "username": "root"}},
                }
            return 404, {"error": f"unexpected {method} {path}"}

        try:
            with LocalRunPodServer(handler) as srv:
                drv = self._driver(srv.base_url, timeout_s=0.15)
                drv._save_api_key("rpa_valid")

                # Case A2: POST times out over real TCP, 1st GET is empty, 2nd GET finds created pod -> adopts it!
                session = drv.provision("A40", "inkling-2-mini-runpod")
                self.assertEqual(len(post_names), 1)
                self.assertEqual(list_calls[0], 2)
                self.assertEqual(session.session_id, "pod_adopted_1")

                # Case B: POST times out and GET never finds pod within window -> capacity=False + name:<pod_name>.
                post_names.clear()
                list_calls[0] = 0
                scenario[0] = "never_found"
                with self.assertRaises(DriverError) as ctx:
                    drv.provision("A40", "inkling-2-mini-runpod")
                self.assertFalse(ctx.exception.capacity)
                self.assertEqual(len(post_names), 1)
                self.assertIn(post_names[0], str(ctx.exception))
                self.assertEqual(ctx.exception.uncertain_session_id, f"name:{post_names[0]}")

                # Case D: POST returns 200 without "id" -> reconciles without posting to next tier.
                post_names.clear()
                list_calls[0] = 0
                scenario[0] = "no_id"
                with self.assertRaises(DriverError) as ctx:
                    drv.provision("A40", "inkling-2-mini-runpod")
                self.assertFalse(ctx.exception.capacity)
                self.assertEqual(len(post_names), 1)
        finally:
            tcp_srv.close()

    def test_provision_cancel_during_poll_deletes_pod_and_marks_cancelled(self) -> None:
        deleted: list[str] = []
        cancelled = [False]

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            if method == "POST" and path == "/v2/pods":
                return 200, {"id": "pod_cancel_me"}
            if method == "GET" and path == "/v2/pods/pod_cancel_me":
                cancelled[0] = True
                return 200, {"id": "pod_cancel_me", "status": "RUNNING", "ssh": {"direct": None}}
            if method == "DELETE" and path == "/v2/pods/pod_cancel_me":
                deleted.append(path)
                return 200, {}
            return 404, {"error": f"unexpected {method} {path}"}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod", should_cancel=lambda: cancelled[0])

        self.assertTrue(ctx.exception.cancelled)
        self.assertFalse(ctx.exception.capacity)
        self.assertIsNone(ctx.exception.uncertain_session_id)
        self.assertEqual(len(deleted), 1)

    def test_missing_availability_returns_none_and_cache_marks_available(self) -> None:
        from engine.state import load_provider_gpu_cache, save_provider_gpu_cache

        payload = {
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
        with LocalRunPodServer(lambda *_a: (200, payload)) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")
            self.assertIsNone(drv.check_availability("A40"))
            self.assertIsNone(drv.check_availability("Unknown GPU"))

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

        def handler(method, path, _query, _headers, _body):
            if path == "/v2/billing/balance":
                return 200, {"balanceAmount": 15.0}
            if path == "/v2/pods":
                return 200, {"pods": []}
            if path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url)
            drv._save_api_key("rpa_valid")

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
            collector_runpod.collect_record(force=True, driver=drv)
            gpu_cache = save_provider_gpu_cache("runpod", [{"id": "NVIDIA A40", "display_name": "A40"}])
            self.assertTrue(collector_runpod._cache_path().is_file())
            self.assertTrue(gpu_cache.is_file())
            drv.logout()
            self.assertFalse(key_file_path().is_file())
            self.assertFalse(collector_runpod._cache_path().is_file())
            self.assertFalse(gpu_cache.is_file())

    def test_post_create_log_or_handoff_failure_never_loses_pod_id(self) -> None:
        tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp_srv.bind(("127.0.0.1", 0))
        tcp_srv.listen(4)
        open_port = int(tcp_srv.getsockname()[1])
        closed_port = free_port()

        target_port = [open_port]
        deletes: list[str] = []

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            if method == "POST" and path == "/v2/pods":
                return 200, {"id": "pod_handoff_1"}
            if method == "GET" and path == "/v2/pods/pod_handoff_1":
                return 200, {
                    "id": "pod_handoff_1",
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "127.0.0.1", "port": target_port[0], "username": "root"}},
                }
            if method == "DELETE" and path == "/v2/pods/pod_handoff_1":
                deletes.append(path)
                return 500, {"error": "offline"}
            return 404, {}

        try:
            with LocalRunPodServer(handler) as srv:
                drv = self._driver(srv.base_url, ssh_ready_timeout_s=0.15)
                drv._save_api_key("rpa_valid")

                # 1. Real unwritable log path (a directory where the .log file should be) must NOT abort provisioning.
                bad_log = drv.log_dir / "inkling-2-mini-runpod.log"
                bad_log.mkdir(parents=True, exist_ok=True)
                session = drv.provision("A40", "inkling-2-mini-runpod")
                self.assertEqual(session.session_id, "pod_handoff_1")
                bad_log.rmdir()

                # 2. Failure waiting for SSH TCP readiness must invoke DELETE /v2/pods/{id} and retain uncertain_session_id if DELETE fails.
                target_port[0] = closed_port
                with self.assertRaises(DriverError) as ctx:
                    drv.provision("A40", "inkling-2-mini-runpod")
                self.assertEqual(len(deletes), 1)
                self.assertEqual(ctx.exception.uncertain_session_id, "pod_handoff_1")
                self.assertFalse(ctx.exception.capacity)
        finally:
            tcp_srv.close()

    def test_ambiguous_create_reconciles_despite_cancel_and_stop_resolves_name_token(self) -> None:
        post_names: list[str] = []
        list_calls = [0]
        deleted: list[str] = []
        late_name = "omarchy-inkling-2-mini-runpod-1700000000-abc123"
        mode = ["cancel_late"]

        def handler(method, path, _query, _headers, body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            if method == "POST" and path == "/v2/pods":
                post_names.append(body["name"])
                time.sleep(0.35)
                return 200, {"id": "too_late"}
            if method == "GET" and path == "/v2/pods":
                list_calls[0] += 1
                if mode[0] == "cancel_late":
                    if list_calls[0] == 1:
                        return 200, {"pods": []}
                    return 200, {"pods": [{"id": "pod_late_cancel", "name": post_names[0], "status": "RUNNING"}]}
                if mode[0] == "stop_late":
                    return 200, {"pods": [{"id": "pod_very_late", "name": late_name, "status": "RUNNING"}]}
                return 200, {"pods": []}
            if method == "DELETE" and path in ("/v2/pods/pod_late_cancel", "/v2/pods/pod_very_late"):
                deleted.append(path)
                return 200, {}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            drv = self._driver(srv.base_url, timeout_s=0.15)
            drv._save_api_key("rpa_valid")

            # 1. Cancel becomes True right after POST; reconciliation STILL runs, finds late pod, and DELETEs it!
            with self.assertRaises(DriverError) as ctx:
                drv.provision("A40", "inkling-2-mini-runpod", should_cancel=lambda: bool(post_names))
            self.assertEqual(list_calls[0], 2)
            self.assertEqual(deleted, ["/v2/pods/pod_late_cancel"])
            self.assertTrue(ctx.exception.cancelled)
            self.assertFalse(ctx.exception.capacity)
            self.assertIsNone(ctx.exception.uncertain_session_id)

            # 2. stop("name:<pod_name>") finds and deletes a late-appearing pod.
            deleted.clear()
            mode[0] = "stop_late"
            drv.stop(f"name:{late_name}")
            self.assertEqual(deleted, ["/v2/pods/pod_very_late"])

            # 3. Empty GET /v2/pods for name:<pod_name> NEVER clears on its own.
            mode[0] = "empty"
            old_name = f"omarchy-inkling-2-mini-runpod-{int(time.time()) - 3600}-def456"
            with self.assertRaises(DriverError) as ctx:
                drv.stop(f"name:{old_name}")
            self.assertTrue(getattr(ctx.exception, "uncertain_not_found", False))
            self.assertIn("--confirm-clear", str(ctx.exception))

    def test_provision_falls_back_from_pod_without_direct_ssh_to_next_tier(self) -> None:
        tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp_srv.bind(("127.0.0.1", 0))
        tcp_srv.listen(4)
        ssh_port = int(tcp_srv.getsockname()[1])

        post_tiers: list[str] = []
        deleted_pods: list[str] = []
        comm_has_direct = [True]

        def handler(method, path, _query, _headers, body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {
                    "gpus": [
                        {
                            "id": "NVIDIA RTX 4000 Ada Generation",
                            "name": "RTX 4000 Ada",
                            "memory": 20,
                            "community": True,
                            "secure": True,
                            "price": {"community": 0.20, "secure": 0.28},
                            "availability": "LOW",
                        }
                    ]
                }
            if method == "POST" and path == "/v2/pods":
                tier = body["cloud"]
                post_tiers.append(tier)
                if tier == "SECURE":
                    return 200, {"id": "pod_sec_nodirect"}
                return 200, {"id": "pod_comm_ok"}
            if method == "GET" and path == "/v2/pods/pod_sec_nodirect":
                return 200, {"id": "pod_sec_nodirect", "status": "RUNNING", "ssh": {"direct": None}}
            if method == "GET" and path == "/v2/pods/pod_comm_ok":
                if not comm_has_direct[0]:
                    return 200, {"id": "pod_comm_ok", "status": "RUNNING", "ssh": {"direct": None}}
                return 200, {
                    "id": "pod_comm_ok",
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "127.0.0.1", "port": ssh_port, "username": "root"}},
                }
            if method == "DELETE" and path.startswith("/v2/pods/"):
                deleted_pods.append(path.rsplit("/", 1)[-1])
                return 200, {}
            return 404, {}

        try:
            with LocalRunPodServer(handler) as srv:
                drv = self._driver(srv.base_url, poll_interval_s=0.04, poll_timeout_s=0.18, ssh_ready_timeout_s=0.3)
                drv._save_api_key("rpa_valid")

                # 1. SECURE fails to expose ssh.direct -> deleted cleanly and falls back to COMMUNITY.
                session = drv.provision("RTX 4000 Ada", "ace-step-1.5-turbo-runpod")
                self.assertEqual(post_tiers, ["SECURE", "COMMUNITY"])
                self.assertEqual(deleted_pods, ["pod_sec_nodirect"])
                self.assertEqual(session.session_id, "pod_comm_ok")
                self.assertEqual(session.meta["cloud"], "COMMUNITY")
                self.assertAlmostEqual(session.meta["cost_rate"], 0.20)

                # 2. If BOTH tiers fail to expose ssh.direct (and both are cleanly deleted),
                # raise capacity=True so cloud_ai can fall back to the next GPU target in the recipe.
                post_tiers.clear()
                deleted_pods.clear()
                comm_has_direct[0] = False
                with self.assertRaises(DriverError) as ctx:
                    drv.provision("RTX 4000 Ada", "ace-step-1.5-turbo-runpod")
                self.assertEqual(post_tiers, ["SECURE", "COMMUNITY"])
                self.assertEqual(deleted_pods, ["pod_sec_nodirect", "pod_comm_ok"])
                self.assertTrue(ctx.exception.capacity)
                self.assertIsNone(ctx.exception.uncertain_session_id)
        finally:
            tcp_srv.close()


def _can_tcp(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    unittest.main()
