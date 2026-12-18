"""Local TCP/HTTP proxy with idle auto-stop watchdog for cloud GPU sessions."""

from __future__ import annotations

import hmac
import http.client
import http.server
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable


_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


def _boottime() -> float:
    """Monotonic clock that includes Linux suspend/sleep time (CLOCK_BOOTTIME)."""
    if hasattr(time, "CLOCK_BOOTTIME"):
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.monotonic()


def _send_notification(
    title: str,
    body: str,
    urgency: str = "normal",
    glyph: str = "󰅟",
    image: str | None = None,
) -> None:
    binary = "/usr/share/omarchy/bin/omarchy-notification-send"
    if not Path(binary).is_file():
        binary = "omarchy-notification-send"
    cmd = [binary, "-u", urgency]
    if image and Path(image).is_file():
        cmd += ["--image", image]
    else:
        cmd += ["-g", glyph]
    cmd += [title, body]
    try:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        pass


class IdleWatchdogProxy:
    """Forwards 127.0.0.1:listen_port -> 127.0.0.1:target_port and triggers auto-stop on idle.

    - Ignores lightweight health probes (`GET /health`, `GET /sdcpp/v1/models/status`) so
      background status checks never keep an idle GPU alive forever.
    - Respects a `hold_dir` containing lock/marker files written by `hold` commands.
    - Sends a desktop warning notification `warn_before_s` seconds before invoking `on_idle`.
    """

    HEALTH_PATHS = (
        "/health",
        "/sdcpp/v1/models/status",
    )
    DEFAULT_MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB
    DEFAULT_CLIENT_READ_TIMEOUT_S = 30.0
    DEFAULT_UPSTREAM_INACTIVITY_TIMEOUT_S = 300.0

    def __init__(
        self,
        listen_port: int,
        target_port: int,
        recipe_name: str,
        idle_timeout_s: float,
        warn_before_s: float = 120.0,
        on_idle: Callable[[], None] | None = None,
        on_warn: Callable[[float], None] | None = None,
        on_tick: Callable[[], None] | None = None,
        hold_dir: Path | None = None,
        poll_interval_s: float = 1.0,
        local_api_key: str = "",
        remote_api_key: str = "",
        max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES,
        client_read_timeout_s: float = DEFAULT_CLIENT_READ_TIMEOUT_S,
        upstream_inactivity_timeout_s: float | None = None,
    ) -> None:
        self.listen_port = listen_port
        self.target_port = target_port
        self.recipe_name = recipe_name
        self.idle_timeout_s = max(0.2, float(idle_timeout_s))
        self.warn_before_s = min(float(warn_before_s), self.idle_timeout_s / 2.0)
        self.on_idle = on_idle
        self.on_warn = on_warn
        self.on_tick = on_tick
        self.hold_dir = hold_dir
        self.poll_interval_s = poll_interval_s
        self._local_key = local_api_key or ""
        self._remote_key = remote_api_key or ""
        self.max_request_body_bytes = max(1, int(max_request_body_bytes))
        self.client_read_timeout_s = max(0.05, float(client_read_timeout_s))
        if upstream_inactivity_timeout_s is not None:
            self.upstream_inactivity_timeout_s = max(0.05, float(upstream_inactivity_timeout_s))
        else:
            self.upstream_inactivity_timeout_s = min(
                self.DEFAULT_UPSTREAM_INACTIVITY_TIMEOUT_S,
                max(5.0, self.idle_timeout_s),
            )

        self._lock = threading.Lock()
        self._last_activity = _boottime()
        self._active_connections = 0
        self._warned = False
        self._stop_event = threading.Event()
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._serve_thread: threading.Thread | None = None
        self._watch_thread: threading.Thread | None = None
        self.bound_port: int = listen_port
        self.triggered_idle: bool = False

    def touch(self) -> None:
        with self._lock:
            self._last_activity = _boottime()
            self._warned = False

    @staticmethod
    def _proc_starttime(pid: int) -> int | None:
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                return None
            fields = stat_text[rparen + 2 :].split()
            if len(fields) > 19:
                return int(fields[19])
        except (OSError, ValueError):
            return None
        return None

    def is_held(self) -> bool:
        if not self.hold_dir or not self.hold_dir.is_dir():
            return False
        alive_hold = False
        for marker in list(self.hold_dir.iterdir()):
            if not marker.is_file():
                continue
            try:
                with marker.open("r", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read(64).strip()
            except OSError:
                try:
                    marker.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            pid_str, sep, start_str = raw.partition(":")
            is_alive = False
            if sep:
                try:
                    pid = int(pid_str.strip())
                    expected_start = int(start_str.strip())
                except ValueError:
                    pid = -1
                    expected_start = -1
                if pid > 0 and expected_start > 0:
                    try:
                        os.kill(pid, 0)
                        actual_start = self._proc_starttime(pid)
                        is_alive = actual_start is not None and actual_start == expected_start
                    except OSError:
                        is_alive = False
            if is_alive:
                alive_hold = True
            else:
                try:
                    marker.unlink(missing_ok=True)
                except OSError:
                    pass
        return alive_hold

    def _rewrite_value(self, header_name: str, value: str) -> str:
        if not self._local_key or not self._remote_key:
            return value
        hname = header_name.strip().lower()
        if hname == "authorization":
            val = value.strip()
            scheme, sp, cred = val.partition(" ")
            if sp and scheme.lower() == "bearer" and hmac.compare_digest(cred.strip(), self._local_key):
                return f"Bearer {self._remote_key}"
            if self._local_key in val:
                return val.replace(self._local_key, self._remote_key)
            return value
        if hname in ("x-api-key", "api-key") and hmac.compare_digest(value.strip(), self._local_key):
            return self._remote_key
        if self._local_key in value:
            return value.replace(self._local_key, self._remote_key)
        return value

    def _rewrite_path(self, path: str) -> str:
        if self._local_key and self._remote_key and self._local_key in path:
            return path.replace(self._local_key, self._remote_key)
        return path

    def _build_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        proxy = self

        class _ForwardingHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = proxy.client_read_timeout_s

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _set_remaining_read_timeout(self, deadline: float) -> bool:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.connection.settimeout(remaining)
                return True

            def _read_exact_bounded(self, length: int, deadline: float) -> tuple[bytes | None, int]:
                """Read exactly `length` bytes before `deadline`; return (data, 0) or (None, http_error_code)."""
                if length > proxy.max_request_body_bytes:
                    return None, 413
                chunks: list[bytes] = []
                remaining = length
                while remaining > 0:
                    if not self._set_remaining_read_timeout(deadline):
                        return None, 408
                    try:
                        piece = self.rfile.read(min(65536, remaining))
                    except TimeoutError:
                        return None, 408
                    if not piece:
                        return None, 400
                    chunks.append(piece)
                    remaining -= len(piece)
                return b"".join(chunks), 0

            def _read_chunked_body(self, deadline: float) -> tuple[bytes | None, int]:
                chunks: list[bytes] = []
                total_bytes = 0
                trailer_bytes = 0
                while True:
                    if not self._set_remaining_read_timeout(deadline):
                        return None, 408
                    try:
                        line = self.rfile.readline(65536)
                    except TimeoutError:
                        return None, 408
                    if not line or not line.endswith(b"\n"):
                        return None, 400
                    size_str = line.split(b";", 1)[0].strip()
                    try:
                        size = int(size_str, 16)
                    except ValueError:
                        return None, 400
                    if size < 0:
                        return None, 400
                    if size == 0:
                        # Consume optional trailer lines until empty CRLF (bounded to 64 KiB).
                        while True:
                            if not self._set_remaining_read_timeout(deadline):
                                return None, 408
                            try:
                                trailer = self.rfile.readline(65536)
                            except TimeoutError:
                                return None, 408
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                            trailer_bytes += len(trailer)
                            if trailer_bytes > 65536:
                                return None, 431
                        return b"".join(chunks), 0
                    if total_bytes + size > proxy.max_request_body_bytes:
                        return None, 413
                    data, err_code = self._read_exact_bounded(size, deadline)
                    if err_code or data is None:
                        return None, err_code or 400
                    crlf, crlf_err = self._read_exact_bounded(2, deadline)
                    if crlf_err or crlf != b"\r\n":
                        return None, crlf_err or 400
                    chunks.append(data)
                    total_bytes += size

            def _handle_any(self) -> None:
                # Enforce single framed request per client connection; never leave an
                # unparsed pipelined/keep-alive tail to be forwarded raw.
                self.close_connection = True
                read_deadline = time.monotonic() + proxy.client_read_timeout_s

                # Reject ambiguous or duplicate framing headers (request-smuggling defense).
                te_vals = self.headers.get_all("transfer-encoding") or []
                cl_vals = self.headers.get_all("content-length") or []
                if te_vals and cl_vals:
                    self.send_error(400, "Ambiguous framing headers")
                    return
                if len(te_vals) > 1 or len(cl_vals) > 1:
                    self.send_error(400, "Duplicate framing headers")
                    return

                body: bytes | None = None
                if te_vals:
                    te_val = str(te_vals[0]).strip().lower()
                    if te_val != "chunked":
                        self.send_error(501, "Unsupported Transfer-Encoding")
                        return
                    body, err_code = self._read_chunked_body(read_deadline)
                    if err_code or body is None:
                        self.send_error(err_code or 400, "Request body rejected")
                        return
                elif cl_vals:
                    try:
                        cl = int(str(cl_vals[0]).strip())
                    except ValueError:
                        self.send_error(400, "Invalid Content-Length")
                        return
                    if cl < 0:
                        self.send_error(400, "Negative Content-Length")
                        return
                    body, err_code = self._read_exact_bounded(cl, read_deadline)
                    if err_code or body is None:
                        self.send_error(err_code or 400, "Request body rejected")
                        return

                is_health = self.command == "GET" and any(
                    self.path.startswith(prefix) for prefix in proxy.HEALTH_PATHS
                )
                counted = False
                if not is_health:
                    proxy.touch()
                    with proxy._lock:
                        proxy._active_connections += 1
                        counted = True

                # Build sanitized per-request upstream headers.
                conn_tokens = {
                    tok.strip().lower()
                    for tok in str(self.headers.get("Connection", "")).split(",")
                    if tok.strip()
                }
                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in _HOP_BY_HOP_HEADERS or kl in conn_tokens or kl in ("content-length", "expect"):
                        continue
                    fwd_headers[k] = proxy._rewrite_value(k, v)
                fwd_headers["Connection"] = "close"
                if body is not None:
                    fwd_headers["Content-Length"] = str(len(body))

                upstream_path = proxy._rewrite_path(self.path)
                conn: http.client.HTTPConnection | None = None
                headers_sent = False
                try:
                    # Per-operation inactivity timeout on upstream: healthy streams keep
                    # resetting the socket read deadline on each chunk, while a stalled
                    # upstream times out and releases _active_connections for idle shutdown.
                    conn = http.client.HTTPConnection(
                        "127.0.0.1",
                        proxy.target_port,
                        timeout=proxy.upstream_inactivity_timeout_s,
                    )
                    conn.connect()
                    conn.request(self.command, upstream_path, body=body, headers=fwd_headers)
                    resp = conn.getresponse()

                    self.connection.settimeout(proxy.client_read_timeout_s)
                    self.send_response(resp.status, resp.reason)
                    resp_conn_tokens = {
                        tok.strip().lower()
                        for tok in str(resp.getheader("Connection", "") or "").split(",")
                        if tok.strip()
                    }
                    upstream_cl = resp.getheader("Content-Length")
                    for rk, rv in resp.getheaders():
                        rkl = rk.lower()
                        if rkl in _HOP_BY_HOP_HEADERS or rkl in resp_conn_tokens or rkl == "content-length":
                            continue
                        self.send_header(rk, rv)

                    use_chunked = upstream_cl is None and self.command != "HEAD" and resp.status not in (204, 304)
                    if upstream_cl is not None:
                        self.send_header("Content-Length", upstream_cl)
                    elif use_chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True

                    if self.command != "HEAD" and resp.status not in (204, 304):
                        while True:
                            chunk = resp.read1(16384)
                            if not chunk:
                                break
                            if not is_health:
                                proxy.touch()
                            if use_chunked:
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                            else:
                                self.wfile.write(chunk)
                            self.wfile.flush()
                        if use_chunked:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                except TimeoutError:
                    if not headers_sent:
                        try:
                            self.send_error(504, "Upstream inactivity timeout")
                        except OSError:
                            pass
                except (OSError, http.client.HTTPException):
                    if not headers_sent:
                        try:
                            self.send_error(502, "Upstream unavailable")
                        except OSError:
                            pass
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except OSError:
                            pass
                    if counted:
                        with proxy._lock:
                            proxy._active_connections = max(0, proxy._active_connections - 1)
                        proxy.touch()

            do_GET = _handle_any
            do_POST = _handle_any
            do_PUT = _handle_any
            do_PATCH = _handle_any
            do_DELETE = _handle_any
            do_OPTIONS = _handle_any
            do_HEAD = _handle_any

        return _ForwardingHandler

    def start(self) -> int:
        class _ReusableServer(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        httpd = _ReusableServer(("127.0.0.1", self.listen_port), self._build_handler())
        httpd.timeout = 0.5
        self._httpd = httpd
        self.bound_port = int(httpd.server_address[1])

        self._serve_thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._serve_thread.start()
        self._watch_thread.start()
        return self.bound_port

    def stop(self) -> None:
        self._stop_event.set()
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except OSError:
                pass

    def wait(self) -> None:
        while not self._stop_event.is_set():
            self._stop_event.wait(0.5)

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.poll_interval_s)
            if self._stop_event.is_set():
                break

            if self.on_tick:
                try:
                    self.on_tick()
                except Exception:
                    pass
                if self._stop_event.is_set():
                    break

            with self._lock:
                active = self._active_connections
                last = self._last_activity
                warned = self._warned

            if active > 0 or self.is_held():
                self.touch()
                continue

            idle_for = _boottime() - last
            remaining = self.idle_timeout_s - idle_for

            if remaining <= self.warn_before_s and not warned and remaining > 0:
                with self._lock:
                    self._warned = True
                if self.on_warn:
                    self.on_warn(remaining)
                else:
                    mins = max(1, int(round(remaining / 60.0)))
                    _send_notification(
                        f"{self.recipe_name} idle — stopping soon",
                        f"No requests received. GPU will shut down in {mins} min to save units.",
                        urgency="normal",
                    )

            if idle_for >= self.idle_timeout_s:
                self.triggered_idle = True
                if self.on_idle:
                    try:
                        self.on_idle()
                    except Exception:
                        pass
                else:
                    _send_notification(
                        f"{self.recipe_name} stopped (idle)",
                        "Cloud GPU was shut down automatically after inactivity.",
                        urgency="normal",
                    )
                self.stop()
                break
