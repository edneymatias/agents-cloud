import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from engine.watchdog import IdleWatchdogProxy


def _start_echo_server() -> tuple[socket.socket, int]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = int(srv.getsockname()[1])

    def run() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                data = conn.recv(4096)
                if data:
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")

    threading.Thread(target=run, daemon=True).start()
    return srv, port


class TestWatchdog(unittest.TestCase):
    def test_proxy_forwards_and_triggers_idle_callback(self) -> None:
        upstream, up_port = _start_echo_server()
        warned = threading.Event()
        idled = threading.Event()

        proxy = IdleWatchdogProxy(
            listen_port=0,
            target_port=up_port,
            recipe_name="GLM-5.3 Flash",
            idle_timeout_s=0.4,
            warn_before_s=0.2,
            on_warn=lambda _rem: warned.set(),
            on_idle=lambda: idled.set(),
            poll_interval_s=0.05,
        )
        try:
            port = proxy.start()
            with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                cli.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n")
                resp = cli.recv(4096)
                self.assertIn(b"200 OK", resp)

            self.assertTrue(warned.wait(timeout=2.0), "Expected idle warning callback")
            self.assertTrue(idled.wait(timeout=2.0), "Expected idle stop callback")
            self.assertTrue(proxy.triggered_idle)
        finally:
            proxy.stop()
            upstream.close()

    def test_hold_marker_pauses_idle_shutdown(self) -> None:
        upstream, up_port = _start_echo_server()
        idled = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            hold_dir = Path(tmp)
            pid = os.getpid()
            start = IdleWatchdogProxy._proc_starttime(pid)
            marker = hold_dir / str(pid)
            marker.write_text(f"{pid}:{start}\n" if start is not None else f"{pid}\n", encoding="utf-8")

            proxy = IdleWatchdogProxy(
                listen_port=0,
                target_port=up_port,
                recipe_name="FLUX.2",
                idle_timeout_s=0.25,
                warn_before_s=0.1,
                on_warn=lambda _rem: None,
                on_idle=lambda: idled.set(),
                hold_dir=hold_dir,
                poll_interval_s=0.05,
            )
            try:
                proxy.start()
                time.sleep(0.35)
                self.assertFalse(idled.is_set(), "Hold marker should prevent idle shutdown")
                marker.unlink()
                self.assertTrue(idled.wait(timeout=1.5), "Should shut down once hold is released")
            finally:
                proxy.stop()
                upstream.close()

    def test_stale_dead_hold_marker_is_purged_and_does_not_block_idle(self) -> None:
        upstream, up_port = _start_echo_server()
        idled = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            hold_dir = Path(tmp)
            # Dead PID marker and mismatched-starttime marker (simulating SIGKILL / PID reuse).
            dead_marker = hold_dir / "9999999"
            dead_marker.write_text("9999999:1\n", encoding="utf-8")
            reused_marker = hold_dir / str(os.getpid())
            reused_marker.write_text(f"{os.getpid()}:1\n", encoding="utf-8")

            proxy = IdleWatchdogProxy(
                listen_port=0,
                target_port=up_port,
                recipe_name="FLUX.2",
                idle_timeout_s=0.25,
                warn_before_s=0.1,
                on_warn=lambda _rem: None,
                on_idle=lambda: idled.set(),
                hold_dir=hold_dir,
                poll_interval_s=0.05,
            )
            try:
                proxy.start()
                self.assertTrue(idled.wait(timeout=1.5), "Stale hold markers must not disable idle shutdown")
                self.assertFalse(dead_marker.exists())
                self.assertFalse(reused_marker.exists())
            finally:
                proxy.stop()
                upstream.close()

    def test_proxy_swaps_shared_local_key_for_ephemeral_remote_key_and_forces_close(self) -> None:
        received: list[bytes] = []
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        up_port = int(srv.getsockname()[1])

        def accept_one() -> None:
            try:
                conn, _ = srv.accept()
                with conn:
                    data = conn.recv(8192)
                    received.append(data)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\nok")
            except OSError:
                pass

        threading.Thread(target=accept_one, daemon=True).start()

        proxy = IdleWatchdogProxy(
            listen_port=0,
            target_port=up_port,
            recipe_name="Inkling 2 Mini",
            idle_timeout_s=30.0,
            local_api_key="shared_local_secret_999",
            remote_api_key="ephemeral_session_tok_abc",
            poll_interval_s=0.1,
        )
        try:
            port = proxy.start()
            with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                cli.sendall(
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Connection: keep-alive\r\n"
                    b"Authorization: Bearer shared_local_secret_999\r\n"
                    b"Content-Length: 2\r\n"
                    b"\r\n{}"
                )
                resp = cli.recv(4096)
                self.assertIn(b"200 OK", resp)
        finally:
            proxy.stop()
            srv.close()

        self.assertEqual(len(received), 1)
        raw_up = received[0]
        self.assertIn(b"Authorization: Bearer ephemeral_session_tok_abc", raw_up)
        self.assertNotIn(b"shared_local_secret_999", raw_up)
        self.assertIn(b"Connection: close", raw_up)
        self.assertNotIn(b"Connection: keep-alive", raw_up)

    def test_pipelined_second_request_never_leaks_local_key_and_smuggling_rejected(self) -> None:
        received: list[bytes] = []
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        up_port = int(srv.getsockname()[1])

        def serve_up() -> None:
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                with conn:
                    conn.settimeout(1.0)
                    chunks: list[bytes] = []
                    try:
                        while True:
                            data = conn.recv(8192)
                            if not data:
                                break
                            chunks.append(data)
                            if b"{}" in b"".join(chunks):
                                break
                    except OSError:
                        pass
                    raw = b"".join(chunks)
                    if raw:
                        received.append(raw)
                        conn.sendall(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Transfer-Encoding: chunked\r\n"
                            b"Content-Type: text/event-stream\r\n\r\n"
                            b"7\r\ndata: 1\r\n"
                            b"7\r\ndata: 2\r\n"
                            b"0\r\n\r\n"
                        )

        threading.Thread(target=serve_up, daemon=True).start()

        proxy = IdleWatchdogProxy(
            listen_port=0,
            target_port=up_port,
            recipe_name="Inkling 2 Mini",
            idle_timeout_s=30.0,
            local_api_key="shared_local_secret_999",
            remote_api_key="ephemeral_session_tok_abc",
            poll_interval_s=0.1,
        )
        try:
            port = proxy.start()
            # Send TWO pipelined HTTP requests in the same TCP write, both carrying the shared local key.
            pipelined = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Connection: keep-alive\r\n"
                b"Authorization: Bearer shared_local_secret_999\r\n"
                b"Content-Length: 2\r\n\r\n{}"
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer shared_local_secret_999\r\n"
                b"Content-Length: 2\r\n\r\n{}"
            )
            with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                cli.sendall(pipelined)
                resp = b""
                while True:
                    part = cli.recv(4096)
                    if not part:
                        break
                    resp += part
            self.assertIn(b"200 OK", resp)
            self.assertIn(b"data: 1", resp)
            self.assertIn(b"data: 2", resp)

            # Ambiguous framing (Transfer-Encoding + Content-Length) must be rejected with 400 without hitting upstream.
            with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                cli.sendall(
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Content-Length: 2\r\n"
                    b"Authorization: Bearer shared_local_secret_999\r\n\r\n0\r\n\r\n"
                )
                bad_resp = cli.recv(4096)
            self.assertIn(b"400", bad_resp)
        finally:
            proxy.stop()
            srv.close()

        self.assertEqual(len(received), 1)
        self.assertNotIn(b"shared_local_secret_999", received[0])
        self.assertIn(b"ephemeral_session_tok_abc", received[0])

    def test_body_size_limits_and_client_read_timeout(self) -> None:
        upstream, up_port = _start_echo_server()
        proxy = IdleWatchdogProxy(
            listen_port=0,
            target_port=up_port,
            recipe_name="Inkling 2 Mini",
            idle_timeout_s=30.0,
            max_request_body_bytes=16,
            client_read_timeout_s=0.15,
            poll_interval_s=0.1,
        )
        try:
            port = proxy.start()
            # 1. Fixed Content-Length exceeding limit -> 413
            with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                cli.sendall(b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: 32\r\n\r\n" + b"a" * 32)
                resp = cli.recv(4096)
            self.assertIn(b"413", resp)

            # 2. Chunked body exceeding cumulative limit -> 413
            with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                cli.sendall(
                    b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
                    b"a\r\n0123456789\r\n"
                    b"a\r\n0123456789\r\n"
                    b"0\r\n\r\n"
                )
                resp = cli.recv(4096)
            self.assertIn(b"413", resp)

            # 3. Slow/stalled client body -> 408
            with socket.create_connection(("127.0.0.1", port), timeout=2) as cli:
                cli.sendall(b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\n12")
                resp = cli.recv(4096)
            self.assertIn(b"408", resp)
        finally:
            proxy.stop()
            upstream.close()

    def test_stalled_upstream_times_out_and_allows_idle_shutdown_while_healthy_stream_continues(self) -> None:
        # Part A: Healthy stream lasting LONGER than upstream_inactivity_timeout_s succeeds because chunks keep arriving.
        stream_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        stream_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        stream_srv.bind(("127.0.0.1", 0))
        stream_srv.listen(4)
        stream_port = int(stream_srv.getsockname()[1])

        def serve_healthy_stream() -> None:
            try:
                conn, _ = stream_srv.accept()
                with conn:
                    conn.recv(4096)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                    for i in range(4):
                        time.sleep(0.1)
                        part = f"tok{i}\n".encode()
                        conn.sendall(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                    conn.sendall(b"0\r\n\r\n")
            except OSError:
                pass

        threading.Thread(target=serve_healthy_stream, daemon=True).start()
        proxy_stream = IdleWatchdogProxy(
            listen_port=0,
            target_port=stream_port,
            recipe_name="Stream",
            idle_timeout_s=5.0,
            upstream_inactivity_timeout_s=0.25,
            poll_interval_s=0.05,
        )
        try:
            p = proxy_stream.start()
            with socket.create_connection(("127.0.0.1", p), timeout=3) as cli:
                cli.sendall(b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
                out = b""
                while True:
                    d = cli.recv(4096)
                    if not d:
                        break
                    out += d
            self.assertIn(b"tok0", out)
            self.assertIn(b"tok3", out)
        finally:
            proxy_stream.stop()
            stream_srv.close()

        # Part B: Stalled upstream times out, releases _active_connections, and allows idle shutdown to trigger.
        stall_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        stall_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        stall_srv.bind(("127.0.0.1", 0))
        stall_srv.listen(4)
        stall_port = int(stall_srv.getsockname()[1])
        release_stall = threading.Event()

        def serve_stalled() -> None:
            try:
                conn, _ = stall_srv.accept()
                with conn:
                    conn.recv(4096)
                    release_stall.wait(timeout=5.0)
            except OSError:
                pass

        threading.Thread(target=serve_stalled, daemon=True).start()
        idled = threading.Event()
        proxy_stall = IdleWatchdogProxy(
            listen_port=0,
            target_port=stall_port,
            recipe_name="Stalled",
            idle_timeout_s=0.3,
            warn_before_s=0.1,
            on_warn=lambda _r: None,
            on_idle=lambda: idled.set(),
            upstream_inactivity_timeout_s=0.2,
            poll_interval_s=0.05,
        )
        try:
            p = proxy_stall.start()
            with socket.create_connection(("127.0.0.1", p), timeout=3) as cli:
                cli.sendall(b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
                resp = cli.recv(4096)
            self.assertIn(b"504", resp)
            self.assertTrue(idled.wait(timeout=2.0), "Stalled upstream must release active count for idle shutdown")
        finally:
            release_stall.set()
            proxy_stall.stop()
            stall_srv.close()

    def test_on_tick_stop_breaks_watch_loop_before_idle_warning(self) -> None:
        warned = threading.Event()
        idled = threading.Event()
        proxy_ref: list[IdleWatchdogProxy] = []

        def stop_on_first_tick() -> None:
            if proxy_ref:
                proxy_ref[0].stop()

        proxy = IdleWatchdogProxy(
            listen_port=0,
            target_port=1,
            recipe_name="DeadTunnel",
            idle_timeout_s=0.2,
            warn_before_s=0.1,
            on_warn=lambda _r: warned.set(),
            on_idle=lambda: idled.set(),
            on_tick=stop_on_first_tick,
            poll_interval_s=0.05,
        )
        proxy_ref.append(proxy)
        try:
            proxy.start()
            proxy.wait()
            self.assertFalse(warned.is_set(), "on_warn must not fire after on_tick stops proxy")
            self.assertFalse(idled.is_set(), "on_idle must not fire after on_tick stops proxy")
        finally:
            proxy.stop()


if __name__ == "__main__":
    unittest.main()
