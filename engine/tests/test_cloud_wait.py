"""Zero-mock tests for availability probing and polite GPU wait loop using real drivers and local servers."""

from __future__ import annotations

import socket
import tempfile
import unittest
from pathlib import Path

from engine.cloud_ai import _AllocationCancelled, _allocate_with_wait
from engine.providers.base import DriverError
from engine.providers.colab import ColabDriver
from engine.providers.runpod import RunPodDriver
from engine.tests.helpers import LocalRunPodServer, ScopedEnv, write_executable, xdg_env


class _VirtualClock:
    """Fast deterministic clock callback passed to _allocate_with_wait so 60s/70s wait math runs instantly."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec


class TestCloudWait(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._env = ScopedEnv(xdg_env(self._root))
        self._env.__enter__()

    def tearDown(self) -> None:
        self._env.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_probe_driver_skips_provision_until_available(self) -> None:
        # Real RunPodDriver talking to a real loopback RunPod HTTP server + real TCP SSH port.
        tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp_srv.bind(("127.0.0.1", 0))
        tcp_srv.listen(4)
        ssh_port = int(tcp_srv.getsockname()[1])

        avail_seq = ["NONE", "NONE", "HIGH"]
        post_count = [0]

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                status = avail_seq.pop(0) if avail_seq else "HIGH"
                return 200, {
                    "gpus": [
                        {
                            "id": "NVIDIA L4",
                            "name": "L4",
                            "memory": 24,
                            "secure": True,
                            "community": True,
                            "price": {"secure": 0.43, "community": 0.39},
                            "availability": status,
                        }
                    ]
                }
            if method == "POST" and path == "/v2/pods":
                post_count[0] += 1
                return 200, {"id": "rp-L4"}
            if method == "GET" and path == "/v2/pods/rp-L4":
                return 200, {
                    "id": "rp-L4",
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "127.0.0.1", "port": ssh_port, "username": "root"}},
                }
            return 404, {}

        try:
            with LocalRunPodServer(handler) as srv:
                drv = RunPodDriver(base_url=srv.base_url, poll_interval_s=0.02, ssh_ready_timeout_s=0.5)
                drv._save_api_key("rpa_valid")
                clock = _VirtualClock()
                progress: list[str] = []

                session, _, prov, gpu = _allocate_with_wait(
                    targets=[{"provider": "runpod", "gpu": "L4"}],
                    rid="ace-step",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda _p, _f, d: progress.append(d),
                    wait_seconds=600,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: drv,
                )
        finally:
            tcp_srv.close()

        self.assertEqual(prov, "runpod")
        self.assertEqual(gpu, "L4")
        self.assertEqual(session.session_id, "rp-L4")
        self.assertEqual(post_count[0], 1)
        self.assertEqual(clock.sleeps, [60, 70])
        self.assertTrue(any("Waiting for GPU" in msg for msg in progress))

    def test_colab_driver_retries_rounds_on_503(self) -> None:
        calls_file = self._root / "colab_wait_calls.log"
        stub = write_executable(
            self._root / "colab_503_then_ok",
            f"#!/usr/bin/env bash\n"
            f'echo "$*" >> "{calls_file}"\n'
            f'n=$(wc -l < "{calls_file}")\n'
            f'if [ "$n" -le 2 ]; then echo "503 Service Unavailable" >&2; exit 1; fi\n'
            f'echo "[colab] Session READY."\n'
            f"exit 0\n",
        )
        drv = ColabDriver(cli_bin=str(stub), retry_delays=(), log_dir=self._root / "logs")
        clock = _VirtualClock()

        session, _, prov, gpu = _allocate_with_wait(
            targets=[
                {"provider": "colab", "gpu": "L4"},
                {"provider": "colab", "gpu": "A100"},
            ],
            rid="ace-step",
            on_target_switch=lambda *_: None,
            on_progress=lambda *_: None,
            wait_seconds=600,
            sleep_fn=clock.sleep,
            clock_fn=clock,
            jitter_fn=lambda: 0,
            driver_getter=lambda _: drv,
        )

        self.assertEqual(prov, "colab")
        self.assertEqual(gpu, "L4")
        self.assertTrue(session.session_id.startswith("omarchy-ace-step-"))
        lines = calls_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("--gpu L4", lines[0])
        self.assertIn("--gpu A100", lines[1])
        self.assertIn("--gpu L4", lines[2])
        self.assertEqual(clock.sleeps, [60])

    def test_non_capacity_error_fails_fast_without_waiting(self) -> None:
        stub = write_executable(
            self._root / "colab_412",
            "#!/usr/bin/env bash\necho 'HTTP 412 session limit reached' >&2\nexit 1\n",
        )
        drv = ColabDriver(cli_bin=str(stub), retry_delays=(), log_dir=self._root / "logs")
        clock = _VirtualClock()

        with self.assertRaises(DriverError) as ctx:
            _allocate_with_wait(
                targets=[{"provider": "colab", "gpu": "L4"}],
                rid="ace-step",
                on_target_switch=lambda *_: None,
                on_progress=lambda *_: None,
                wait_seconds=600,
                sleep_fn=clock.sleep,
                clock_fn=clock,
                jitter_fn=lambda: 0,
                driver_getter=lambda _: drv,
            )

        self.assertIn("session limit", str(ctx.exception).lower())
        self.assertEqual(clock.sleeps, [])

    def test_uncertain_session_id_is_never_retried(self) -> None:
        post_count = [0]

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            if method == "POST" and path == "/v2/pods":
                post_count[0] += 1
                return 200, {"id": "pod_billable_99"}
            if method == "GET" and path == "/v2/pods/pod_billable_99":
                return 200, {"id": "pod_billable_99", "status": "ERROR"}
            if method == "DELETE" and path == "/v2/pods/pod_billable_99":
                return 500, {"error": "delete failed"}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            drv = RunPodDriver(base_url=srv.base_url, poll_interval_s=0.02)
            drv._save_api_key("rpa_valid")
            clock = _VirtualClock()

            with self.assertRaises(DriverError) as ctx:
                _allocate_with_wait(
                    targets=[
                        {"provider": "runpod", "gpu": "A40"},
                        {"provider": "runpod", "gpu": "RTX A6000"},
                    ],
                    rid="inkling-2-mini-runpod",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda *_: None,
                    wait_seconds=600,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: drv,
                )

        self.assertEqual(ctx.exception.uncertain_session_id, "pod_billable_99")
        self.assertEqual(post_count[0], 1)
        self.assertEqual(clock.sleeps, [])

    def test_insufficient_balance_fails_fast_without_retrying_next_gpu(self) -> None:
        post_count = [0]

        def handler(method, path, _query, _headers, _body):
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
                post_count[0] += 1
                return 400, {"detail": "Insufficient balance"}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            drv = RunPodDriver(base_url=srv.base_url)
            drv._save_api_key("rpa_valid")
            clock = _VirtualClock()
            with self.assertRaises(DriverError) as ctx:
                _allocate_with_wait(
                    targets=[
                        {"provider": "runpod", "gpu": "A40"},
                        {"provider": "runpod", "gpu": "RTX A6000"},
                    ],
                    rid="inkling-2-mini-runpod",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda *_: None,
                    wait_seconds=600,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: drv,
                )

        self.assertIn("Insufficient balance", str(ctx.exception))
        self.assertEqual(post_count[0], 1)
        self.assertEqual(clock.sleeps, [])

    def test_cancelled_provision_maps_to_allocation_cancelled_unless_uncertain(self) -> None:
        # 1. Clean cancel during RunPod poll (DELETE succeeds -> _AllocationCancelled).
        cancel_flag = [False]
        delete_code = [200]

        def handler(method, path, _query, _headers, _body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {"gpus": []}
            if method == "POST" and path == "/v2/pods":
                return 200, {"id": "pod_cancel_1"}
            if method == "GET" and path == "/v2/pods/pod_cancel_1":
                cancel_flag[0] = True
                return 200, {"id": "pod_cancel_1", "status": "STARTING"}
            if method == "DELETE" and path == "/v2/pods/pod_cancel_1":
                return delete_code[0], {}
            return 404, {}

        with LocalRunPodServer(handler) as srv:
            drv = RunPodDriver(base_url=srv.base_url, poll_interval_s=0.02)
            drv._save_api_key("rpa_valid")
            clock = _VirtualClock()
            with self.assertRaises(_AllocationCancelled):
                _allocate_with_wait(
                    targets=[{"provider": "runpod", "gpu": "A40"}],
                    rid="inkling-2-mini-runpod",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda *_: None,
                    wait_seconds=600,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: drv,
                    should_cancel=lambda: cancel_flag[0],
                )

            # 2. Cancel when DELETE fails (500) -> preserves DriverError with uncertain_session_id!
            cancel_flag[0] = False
            delete_code[0] = 500
            with self.assertRaises(DriverError) as ctx:
                _allocate_with_wait(
                    targets=[{"provider": "runpod", "gpu": "A40"}],
                    rid="inkling-2-mini-runpod",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda *_: None,
                    wait_seconds=600,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: drv,
                    should_cancel=lambda: cancel_flag[0],
                )
            self.assertEqual(ctx.exception.uncertain_session_id, "pod_cancel_1")

    def test_runpod_two_pool_secure_first_then_community_cheapest(self) -> None:
        tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp_srv.bind(("127.0.0.1", 0))
        tcp_srv.listen(4)
        ssh_port = int(tcp_srv.getsockname()[1])

        attempts: list[tuple[str, str]] = []
        allow_secure_4090 = [True]

        def handler(method, path, _query, _headers, body):
            if method == "GET" and path == "/v2/catalog/gpus":
                return 200, {
                    "gpus": [
                        {
                            "id": "NVIDIA RTX A4000",
                            "name": "RTX A4000",
                            "memory": 16,
                            "secure": True,
                            "community": True,
                            "price": {"secure": 0.25, "community": 0.17},
                            "availability": "LOW",
                        },
                        {
                            "id": "NVIDIA GeForce RTX 4090",
                            "name": "RTX 4090",
                            "memory": 24,
                            "secure": True,
                            "community": True,
                            "price": {"secure": 0.89, "community": 0.34},
                            "availability": "LOW",
                        },
                    ]
                }
            if method == "POST" and path == "/v2/pods":
                tier = body["cloud"]
                gid = body["gpu"]["id"]
                attempts.append((tier, gid))
                if tier == "SECURE" and gid == "NVIDIA RTX A4000":
                    return 400, {"detail": "There are no longer any instances available."}
                if tier == "SECURE" and gid == "NVIDIA GeForce RTX 4090":
                    if allow_secure_4090[0]:
                        return 200, {"id": "pod_sec_4090"}
                    return 400, {"detail": "There are no longer any instances available."}
                if tier == "COMMUNITY" and gid == "NVIDIA RTX A4000":
                    return 200, {"id": "pod_comm_a4000"}
                return 400, {"detail": "There are no longer any instances available."}
            if method == "GET" and path.startswith("/v2/pods/"):
                pid = path.rsplit("/", 1)[-1]
                return 200, {
                    "id": pid,
                    "status": "RUNNING",
                    "ssh": {"direct": {"host": "127.0.0.1", "port": ssh_port, "username": "root"}},
                }
            return 404, {}

        targets = [
            {"provider": "runpod", "gpu": "RTX A4000", "cost_rate": 0.25, "community_price": 0.17, "available": True},
            {"provider": "runpod", "gpu": "RTX 4090", "cost_rate": 0.89, "community_price": 0.34, "available": True},
        ]
        try:
            with LocalRunPodServer(handler) as srv:
                drv = RunPodDriver(base_url=srv.base_url, poll_interval_s=0.02, ssh_ready_timeout_s=0.5)
                drv._save_api_key("rpa_valid")
                clock = _VirtualClock()

                # 1. RTX A4000 SECURE out of stock -> tries RTX 4090 SECURE BEFORE ever touching COMMUNITY!
                sess1, _, _, gpu1 = _allocate_with_wait(
                    targets=targets,
                    rid="ace-step-1.5-turbo-runpod",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda *_: None,
                    wait_seconds=60,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: drv,
                )
                self.assertEqual(attempts, [("SECURE", "NVIDIA RTX A4000"), ("SECURE", "NVIDIA GeForce RTX 4090")])
                self.assertEqual(gpu1, "RTX 4090")
                self.assertEqual(sess1.meta["cloud"], "SECURE")

                # 2. Both GPUs out of stock in SECURE -> falls back to COMMUNITY pool (cheapest community_price first)!
                attempts.clear()
                allow_secure_4090[0] = False
                sess2, _, _, gpu2 = _allocate_with_wait(
                    targets=targets,
                    rid="ace-step-1.5-turbo-runpod",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda *_: None,
                    wait_seconds=60,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: drv,
                )
                self.assertEqual(
                    attempts,
                    [
                        ("SECURE", "NVIDIA RTX A4000"),
                        ("SECURE", "NVIDIA GeForce RTX 4090"),
                        ("COMMUNITY", "NVIDIA RTX A4000"),
                    ],
                )
                self.assertEqual(gpu2, "RTX A4000")
                self.assertEqual(sess2.meta["cloud"], "COMMUNITY")
        finally:
            tcp_srv.close()


if __name__ == "__main__":
    unittest.main()
