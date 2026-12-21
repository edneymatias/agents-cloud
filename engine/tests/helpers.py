"""Zero-mock local test harnesses: real loopback HTTP servers, real unprivileged sshd, and real subprocesses."""

from __future__ import annotations

import http.server
import json
import os
import socket
import stat
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable


class ScopedEnv:
    """Context manager that mutates os.environ and restores exact prior state on exit."""

    def __init__(self, updates: dict[str, str | None]) -> None:
        self._updates = updates
        self._prior: dict[str, str | None] = {}

    def __enter__(self) -> ScopedEnv:
        for key, val in self._updates.items():
            self._prior[key] = os.environ.get(key)
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        return self

    def __exit__(self, *_exc: object) -> None:
        for key, old in self._prior.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def xdg_env(root: Path, **extra: str | None) -> dict[str, str | None]:
    env: dict[str, str | None] = {
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_STATE_HOME": str(root / "state"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_DATA_HOME": str(root / "data"),
        "PI_CODING_AGENT_DIR": str(root / "pi-empty"),
        "OMARCHY_NO_NOTIFY": "1",
        "RUNPOD_API_KEY": None,
        "OMARCHY_RUNPOD_API_BASE": None,
        "OMARCHY_COLAB_BIN": None,
    }
    env.update(extra)
    return env


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def write_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def wait_until(predicate: Callable[[], bool], timeout_s: float = 5.0, interval_s: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


class LocalRunPodServer:
    """Real loopback HTTP server speaking RunPod REST v2 over real TCP sockets."""

    def __init__(
        self,
        handler: Callable[[str, str, dict[str, list[str]], dict[str, str], Any], tuple[int, Any]],
    ) -> None:
        self._handler = handler
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> LocalRunPodServer:
        srv_self = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _dispatch(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b""
                body: Any = None
                if raw_body:
                    try:
                        body = json.loads(raw_body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        body = raw_body.decode("utf-8", errors="replace")
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                rec = {
                    "method": self.command.upper(),
                    "path": parsed.path,
                    "full_path": self.path,
                    "query": query,
                    "headers": hdrs,
                    "body": body,
                }
                with srv_self._lock:
                    srv_self.requests.append(rec)

                result = srv_self._handler(self.command.upper(), parsed.path, query, hdrs, body)
                if result is None:
                    # Handler intentionally closed without response (simulating dropped socket).
                    return
                code, payload = result
                if isinstance(payload, (dict, list)):
                    out = json.dumps(payload).encode("utf-8")
                    ctype = "application/json"
                elif isinstance(payload, bytes):
                    out = payload
                    ctype = "application/octet-stream"
                else:
                    out = str(payload).encode("utf-8")
                    ctype = "text/plain; charset=utf-8"

                try:
                    self.send_response(int(code))
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(out)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if out:
                        self.wfile.write(out)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            do_GET = _dispatch
            do_POST = _dispatch
            do_DELETE = _dispatch
            do_PUT = _dispatch
            do_PATCH = _dispatch

        class _Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        httpd = _Server(("127.0.0.1", 0), _Handler)
        self._httpd = httpd
        port = int(httpd.server_address[1])
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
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

    def __enter__(self) -> LocalRunPodServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


class LocalSSHD:
    """Real unprivileged OpenSSH server on 127.0.0.1:0 for live SSH bootstrap & ssh -N tunnel tests."""

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.host_key = workdir / "sshd_host_ed25519"
        self.client_key = workdir / "client_ed25519"
        self.auth_keys = workdir / "authorized_keys"
        self.pid_file = workdir / "sshd.pid"
        self.port: int = 0
        self.user: str = os.environ.get("USER") or "matias"
        self._proc: subprocess.Popen[str] | None = None

    def allow_public_key(self, pub_text: str) -> None:
        existing = self.auth_keys.read_text(encoding="utf-8") if self.auth_keys.is_file() else ""
        line = pub_text.strip()
        if line and line not in existing:
            self.auth_keys.write_text(existing + line + "\n", encoding="utf-8")
            self.auth_keys.chmod(0o600)

    def start(self) -> LocalSSHD:
        self.workdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(self.host_key)],
            check=True,
        )
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(self.client_key)],
            check=True,
        )
        self.auth_keys.write_text((self.workdir / "client_ed25519.pub").read_text(encoding="utf-8"), encoding="utf-8")
        self.auth_keys.chmod(0o600)

        self.port = free_port()
        sshd_bin = "/usr/sbin/sshd" if Path("/usr/sbin/sshd").is_file() else "sshd"
        self._proc = subprocess.Popen(
            [
                sshd_bin,
                "-D",
                "-e",
                "-f",
                "/dev/null",
                "-p",
                str(self.port),
                "-o",
                "ListenAddress=127.0.0.1",
                "-h",
                str(self.host_key),
                "-o",
                f"AuthorizedKeysFile={self.auth_keys}",
                "-o",
                f"PidFile={self.pid_file}",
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
            stderr=subprocess.PIPE,
            text=True,
        )
        ready = wait_until(self._can_connect, timeout_s=5.0, interval_s=0.05)
        if not ready:
            self.stop()
            raise RuntimeError(f"LocalSSHD failed to start on 127.0.0.1:{self.port}")
        return self

    def _can_connect(self) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                return True
        except OSError:
            return False

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except OSError:
                    pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass

    def __enter__(self) -> LocalSSHD:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
