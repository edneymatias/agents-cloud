"""Local TCP/HTTP proxy with idle auto-stop watchdog for cloud GPU sessions."""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable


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

    HEALTH_PREFIXES = (
        b"GET /health",
        b"GET /sdcpp/v1/models/status",
    )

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

        self._lock = threading.Lock()
        self._last_activity = _boottime()
        self._active_connections = 0
        self._warned = False
        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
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
                raw = marker.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            pid_str, _, start_str = raw.partition(":")
            pid_token = pid_str.strip() or marker.name
            try:
                pid = int(pid_token)
            except ValueError:
                # Non-PID hold file: remove stale unknown markers rather than disabling auto-stop forever.
                try:
                    marker.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            expected_start: int | None = None
            if start_str.strip():
                try:
                    expected_start = int(start_str.strip())
                except ValueError:
                    expected_start = -1
            is_alive = False
            if pid > 0:
                try:
                    os.kill(pid, 0)
                    is_alive = True
                except OSError:
                    is_alive = False
            if is_alive and expected_start is not None:
                actual_start = self._proc_starttime(pid)
                if actual_start is None or actual_start != expected_start:
                    is_alive = False
            if is_alive:
                alive_hold = True
            else:
                try:
                    marker.unlink(missing_ok=True)
                except OSError:
                    pass
        return alive_hold

    def start(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", self.listen_port))
        sock.listen(64)
        sock.settimeout(0.5)
        self._server_sock = sock
        self.bound_port = int(sock.getsockname()[1])

        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._accept_thread.start()
        self._watch_thread.start()
        return self.bound_port

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None

    def wait(self) -> None:
        while not self._stop_event.is_set():
            self._stop_event.wait(0.5)

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set() and self._server_sock:
            try:
                client, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(client,), daemon=True).start()

    def _handle_client(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        counted = False
        try:
            client.settimeout(10.0)
            first_chunk = client.recv(65536)
            if not first_chunk:
                return

            is_health = any(first_chunk.startswith(prefix) for prefix in self.HEALTH_PREFIXES)
            if not is_health:
                self.touch()
                with self._lock:
                    self._active_connections += 1
                    counted = True

            upstream = socket.create_connection(("127.0.0.1", self.target_port), timeout=10.0)
            client.settimeout(None)
            upstream.settimeout(None)
            upstream.sendall(first_chunk)

            def pipe(src: socket.socket, dst: socket.socket, mark_activity: bool) -> None:
                try:
                    while True:
                        data = src.recv(65536)
                        if not data:
                            break
                        if mark_activity:
                            self.touch()
                        dst.sendall(data)
                except OSError:
                    pass
                finally:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass

            t1 = threading.Thread(target=pipe, args=(client, upstream, not is_health), daemon=True)
            t2 = threading.Thread(target=pipe, args=(upstream, client, not is_health), daemon=True)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        except OSError:
            pass
        finally:
            if counted:
                with self._lock:
                    self._active_connections = max(0, self._active_connections - 1)
                self.touch()
            for s in (client, upstream):
                if s:
                    try:
                        s.close()
                    except OSError:
                        pass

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
