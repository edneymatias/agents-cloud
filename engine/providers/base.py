"""Abstract driver contract for on-demand cloud GPU providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import subprocess
import time
from typing import IO, Any, Callable


def run_cancelable_ssh(
    cmd: list[str],
    script_input: str,
    stdout_file: IO[str],
    timeout_s: float = 1800.0,
    should_cancel: Callable[[], bool] | None = None,
) -> int:
    """Run an SSH bootstrap script while polling `should_cancel` so Stop interrupts immediately."""
    if should_cancel and should_cancel():
        raise DriverError("Bootstrap cancelled.", cancelled=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=stdout_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.stdin is not None:
        try:
            proc.stdin.write(script_input)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
    deadline = time.monotonic() + float(timeout_s)
    while True:
        rc = proc.poll()
        if rc is not None:
            return rc
        if should_cancel and should_cancel():
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except OSError:
                    pass
            raise DriverError("Bootstrap cancelled.", cancelled=True)
        if time.monotonic() >= deadline:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except OSError:
                    pass
            raise subprocess.TimeoutExpired(cmd, timeout_s)
        time.sleep(0.25)


class DriverError(RuntimeError):
    """Raised when a cloud provider operation fails."""

    def __init__(
        self,
        message: str = "",
        *,
        capacity: bool = False,
        cancelled: bool = False,
        uncertain_session_id: str | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.capacity = bool(capacity)
        self.cancelled = bool(cancelled)
        self.uncertain_session_id = uncertain_session_id
        self.http_status = http_status


@dataclass
class UsageSnapshot:
    provider: str
    authenticated: bool
    remaining: float | None = None
    total: float | None = None
    burn_rate_per_hour: float | None = None
    unit: str = "CU"
    eligible_gpus: list[str] = field(default_factory=list)
    active_sessions: list[dict[str, Any]] = field(default_factory=list)
    raw: str = ""
    error: str = ""


@dataclass
class SessionHandle:
    provider: str
    session_id: str
    gpu: str
    recipe_id: str
    remote_port: int
    local_port: int
    internal_tunnel_port: int | None = None
    tunnel_pid: int | None = None
    watchdog_pid: int | None = None
    started_ms: int = 0
    log_path: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TunnelHandle:
    local_port: int
    remote_port: int
    pid: int | None = None


ProgressCallback = Callable[[str, float | None, str], None]


class CloudDriver(ABC):
    """Minimal contract every cloud GPU provider (colab, runpod, aws, do...) implements."""

    id: str
    display_name: str
    cost_unit: str
    supports_api_key_login: bool = False

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return (ok, reason) indicating whether the provider CLI/SDK is installed."""

    @abstractmethod
    def is_authenticated(self) -> bool:
        """Return True if the user currently has a valid sign-in for this provider."""

    @abstractmethod
    def login(self) -> None:
        """Run interactive authentication for this provider."""

    @abstractmethod
    def usage(self) -> UsageSnapshot:
        """Query remaining balance/units, current burn rate, and active sessions."""

    def check_availability(self, gpu: str) -> bool | None:
        """Probe whether `gpu` currently has pool capacity without allocating a VM.

        Returns True if available, False if currently unavailable, or None when the
        provider has no dry-run capacity endpoint (e.g. Google Colab) and must probe
        via `provision()`.
        """
        return None

    @abstractmethod
    def provision(
        self,
        gpu: str,
        recipe_id: str,
        on_progress: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> SessionHandle:
        """Allocate a remote GPU runtime and return a SessionHandle."""

    @abstractmethod
    def bootstrap(
        self,
        session: SessionHandle,
        runtime: dict[str, Any],
        recipe: dict[str, Any],
        api_key: str,
        on_progress: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        """Install/download and start the model server inside the allocated runtime."""

    @abstractmethod
    def open_tunnel(
        self,
        session: SessionHandle,
        remote_port: int,
        local_port: int,
    ) -> TunnelHandle:
        """Forward remote_port on the GPU instance to 127.0.0.1:local_port."""

    @abstractmethod
    def status(self, session_id: str) -> str:
        """Return unit state: active, activating, inactive, or failed."""

    @abstractmethod
    def stop(self, session_id: str) -> None:
        """Terminate the remote GPU runtime and release billing."""

    @abstractmethod
    def logs(self, session_id: str, lines: int = 100) -> str:
        """Return recent logs for a session."""
