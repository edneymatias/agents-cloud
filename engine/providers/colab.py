"""Google Colab driver backed by the official google-colab-cli (`colab`)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .base import (
    CloudDriver,
    DriverError,
    ProgressCallback,
    SessionHandle,
    TunnelHandle,
    UsageSnapshot,
    run_cancelable_ssh,
)

# Fast retry schedule for transient Colab 503 capacity responses so multi-GPU
# fallback cascades (`L4 -> A100 -> G4`) fail over in seconds rather than minutes.
DEFAULT_RETRY_DELAYS = (5,)


def _strip_colab_notice_lines(text: str) -> str:
    """Drop `[colab] ...` status/update-banner lines emitted to stdout by google-colab-cli."""
    lines = [
        ln
        for ln in (text or "").splitlines()
        if not (ln.lstrip().startswith("[colab]") and "| Hardware:" not in ln)
    ]
    return "\n".join(lines).strip()


def parse_colab_usage_output(usage_text: str, sessions_text: str = "") -> UsageSnapshot:
    """Parse `colab usage` and `colab sessions` output into a UsageSnapshot.

    Supports both JSON output (if `--json` is supported) and human-readable CLI output
    such as:
      Compute units balance: 184.50 CU
      Consumption rate: 10.05 CU/hr
    """
    remaining: float | None = None
    total: float | None = None
    burn_rate: float | None = None
    sessions: list[dict[str, Any]] = []

    raw_usage = (usage_text or "").strip()
    clean_usage = _strip_colab_notice_lines(usage_text)
    if clean_usage.startswith("{"):
        try:
            data = json.loads(clean_usage)
            for key in ("remaining", "balance", "compute_units", "computeUnits", "ccuBalance"):
                if isinstance(data.get(key), (int, float)):
                    remaining = float(data[key])
                    break
            for key in ("total", "monthly_quota", "included", "limit"):
                if isinstance(data.get(key), (int, float)):
                    total = float(data[key])
                    break
            for key in ("burn_rate", "rate", "consumption_rate", "consumptionRate"):
                if isinstance(data.get(key), (int, float)):
                    burn_rate = float(data[key])
                    break
        except json.JSONDecodeError:
            pass

    if remaining is None:
        m = re.search(
            r"^\s*(?:(?:current|paid|compute\s+units?)\s+)*(?:balance|remaining|available|compute\s+units?)\b[^\n0-9-]*([0-9]+(?:\.[0-9]+)?)(?!\.\d)\s*(?:cu|ccu|compute\s+units?|units?)?",
            clean_usage,
            re.IGNORECASE | re.MULTILINE,
        )
        if m:
            remaining = float(m.group(1))

    if total is None:
        m = re.search(
            r"(?:total|quota|included|of)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)(?!\.\d)\s*(?:cu|ccu|units?)",
            clean_usage,
            re.IGNORECASE,
        )
        if m:
            total = float(m.group(1))

    if burn_rate is None:
        m = re.search(
            r"(?:usage\s+rate|burn\s+rate|consumption\s+rate|rate)[^\n0-9-]*([0-9]+(?:\.[0-9]+)?)(?!\.\d)\s*(?:(?:cu|ccu)\s*)?/\s*h",
            clean_usage,
            re.IGNORECASE,
        )
        if m:
            burn_rate = float(m.group(1))

    raw_sessions = _strip_colab_notice_lines(sessions_text)
    parsed_json_sessions = False
    if raw_sessions.startswith("[") or raw_sessions.startswith("{"):
        try:
            parsed = json.loads(raw_sessions)
            if isinstance(parsed, list):
                sessions = [s for s in parsed if isinstance(s, dict)]
                parsed_json_sessions = True
            elif isinstance(parsed, dict) and isinstance(parsed.get("sessions"), list):
                sessions = [s for s in parsed["sessions"] if isinstance(s, dict)]
                parsed_json_sessions = True
        except json.JSONDecodeError:
            pass
    if raw_sessions and not parsed_json_sessions:
        for line in raw_sessions.splitlines():
            stripped = line.strip()
            if not stripped or stripped.lower().startswith(("session", "name", "id", "---", "no active")):
                continue
            m_sess = re.match(r"^\[([^\]]+)\]\s+(\S+)", stripped)
            if m_sess:
                sessions.append({"id": m_sess.group(1), "endpoint": m_sess.group(2), "raw": stripped})
                continue
            parts = stripped.split()
            if parts:
                sessions.append({"id": parts[0], "raw": stripped})

    return UsageSnapshot(
        provider="colab",
        authenticated=True,
        remaining=remaining,
        total=total,
        burn_rate_per_hour=burn_rate,
        unit="CU",
        active_sessions=sessions,
        raw=raw_usage,
    )


def parse_eligible_gpus_from_log(log_text: str) -> list[str]:
    """Extract the most recent `eligibleGpus` list logged from Colab's /tun/m/ccu-info."""
    matches = re.findall(r'"eligibleGpus"\s*:\s*(\[[^\]]*\])', log_text or "")
    for raw in reversed(matches):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(g).strip().upper() for g in parsed if str(g).strip()]
        except json.JSONDecodeError:
            continue
    return []


def summarize_colab_error(output: str, gpu: str) -> str:
    """Turn a verbose Rich traceback from google-colab-cli into a clean 1-line UI message."""
    lines = [
        ln.strip()
        for ln in (output or "").splitlines()
        if ln.strip() and not ln.lstrip().startswith(("╭", "│", "╰"))
    ]
    joined = " ".join(lines)
    low = joined.lower()
    if "timed out" in low:
        return f"Colab {gpu} allocation timed out — try again shortly"
    if "service unavailable" in low or re.search(r"\b503\b", low):
        return f"Colab {gpu} temporarily unavailable (503) — try again shortly"
    if "too many" in low or "toomanyassignments" in low or re.search(r"\b412\b", low):
        return "Colab session limit reached — stop an active session first"
    if "unauthorized" in low or "invalid_grant" in low or re.search(r"\b(?:401|403)\b", low):
        return "Google Colab sign-in expired — sign in again"
    for line in reversed(lines):
        if "error:" in line.lower():
            return line[:140]
    return (lines[-1] if lines else f"Failed to allocate Colab {gpu}")[:140]


def is_transient_colab_error(output: str) -> bool:
    """Detect retryable HTTP 503 / capacity / rate-limit errors from Colab."""
    text = (output or "").lower()
    return any(
        token in text
        for token in (
            "503",
            "service unavailable",
            "temporarily unavailable",
            "rate limit",
            "too many requests",
            "429",
            "capacity",
            "try again",
        )
    )


class ColabDriver(CloudDriver):
    id = "colab"
    display_name = "Google Colab"
    cost_unit = "CU"
    BOOTSTRAP_SSH_429_DELAYS = (20, 35, 50, 65)

    def __init__(
        self,
        cli_bin: str | None = None,
        retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
        log_dir: Path | None = None,
        venv_dir: Path | None = None,
        lockfile_path: Path | None = None,
        bootstrap_429_delays: tuple[float, ...] | None = None,
        provision_timeout_s: float = 90.0,
        tunnel_wait_timeout_s: float = 45.0,
        stop_retry_delays: tuple[float, ...] = (3.0, 6.0, 12.0),
    ) -> None:
        env_bin = os.environ.get("OMARCHY_COLAB_BIN", "").strip()
        self._explicit_cli = bool(cli_bin or env_bin)
        self.cli_bin = cli_bin or env_bin or "colab"
        self.retry_delays = retry_delays
        self._custom_venv_dir = venv_dir
        self._custom_lockfile_path = lockfile_path
        self.bootstrap_429_delays = (
            bootstrap_429_delays if bootstrap_429_delays is not None else self.BOOTSTRAP_SSH_429_DELAYS
        )
        self.provision_timeout_s = max(0.05, float(provision_timeout_s))
        self.tunnel_wait_timeout_s = max(0.2, float(tunnel_wait_timeout_s))
        self.stop_retry_delays = tuple(float(d) for d in stop_retry_delays)
        self.log_dir = log_dir or (
            Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
            / "omarchy"
            / "cloud-models"
            / "logs"
        )

    def _venv_dir(self) -> Path:
        if self._custom_venv_dir is not None:
            return self._custom_venv_dir
        data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        sha = self._lockfile_sha256()[:16] or "unverified"
        return data_home / "omarchy" / "cloud-models" / f"colab-venv-{sha}"

    def _lockfile_path(self) -> Path:
        if self._custom_lockfile_path is not None:
            return self._custom_lockfile_path
        return Path(__file__).resolve().with_name("colab-cli.requirements.txt")

    def _lockfile_sha256(self) -> str:
        lockfile = self._lockfile_path()
        if not lockfile.is_file():
            return ""
        return hashlib.sha256(lockfile.read_bytes()).hexdigest()

    def _venv_stamp_path(self) -> Path:
        return self._venv_dir() / ".lockfile.sha256"

    def _has_verified_venv(self) -> bool:
        venv_bin = self._venv_dir() / "bin" / "colab"
        stamp = self._venv_stamp_path()
        expected = self._lockfile_sha256()
        if not expected or not venv_bin.is_file() or not stamp.is_file():
            return False
        try:
            return stamp.read_text(encoding="utf-8").strip() == expected
        except OSError:
            return False

    def _resolve_cli(self) -> str | None:
        # Separately managed CLI requires explicit opt-in via OMARCHY_COLAB_BIN (or cli_bin).
        if self._explicit_cli:
            resolved = shutil.which(self.cli_bin)
            if resolved:
                return resolved
            if Path(self.cli_bin).is_file():
                return self.cli_bin
            return None
        if self._has_verified_venv():
            return str(self._venv_dir() / "bin" / "colab")
        return None

    def _require_cli(self) -> str:
        binary = self._resolve_cli()
        if not binary:
            raise DriverError(
                "Verified google-colab-cli environment is not installed. Sign in to Google Colab to install it."
            )
        return binary

    def _run(
        self,
        args: list[str],
        timeout: float = 120,
        check: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        binary = self._require_cli()
        cmd = [binary, *args]
        env = None
        if extra_env:
            env = {**os.environ, **extra_env}
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        except FileNotFoundError as exc:
            raise DriverError(
                "google-colab-cli is not installed yet — click Sign in to install the verified environment."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise DriverError(f"Command timed out: {' '.join(cmd)}") from exc

        if check and proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            raise DriverError(msg)
        return proc

    def is_available(self) -> tuple[bool, str]:
        if not self._resolve_cli():
            return False, "google-colab-cli (`colab`) not found"
        return True, ""

    def ensure_installed(self) -> str:
        """Ensure the reviewed, hash-pinned google-colab-cli venv is installed and verified."""
        if self._explicit_cli:
            resolved = self._resolve_cli()
            if not resolved:
                raise DriverError(f"Explicitly configured Colab CLI not found: {self.cli_bin}")
            return resolved

        if self._has_verified_venv():
            return str(self._venv_dir() / "bin" / "colab")

        lockfile = self._lockfile_path()
        expected_sha = self._lockfile_sha256()
        if not lockfile.is_file() or not expected_sha:
            raise DriverError(f"Pinned requirements lockfile missing: {lockfile}")

        venv_dir = self._venv_dir()
        venv_python = venv_dir / "bin" / "python"
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        # Fail closed: never build over an existing or partially cleaned environment.
        if venv_dir.exists() or venv_dir.is_symlink():
            try:
                if venv_dir.is_symlink() or venv_dir.is_file():
                    venv_dir.unlink()
                else:
                    shutil.rmtree(venv_dir)
            except OSError as exc:
                raise DriverError(
                    f"Cannot remove unverified Colab CLI environment at {venv_dir}: {exc}"
                ) from exc
            if venv_dir.exists() or venv_dir.is_symlink():
                raise DriverError(
                    f"Unverified Colab CLI environment still exists after cleanup: {venv_dir}"
                )

        try:
            uv_bin = shutil.which("uv")
            if uv_bin:
                print("Installing hash-pinned google-colab-cli via uv...")
                vproc = subprocess.run([uv_bin, "venv", "--python", "3.13", str(venv_dir)])
                if vproc.returncode != 0:
                    if venv_dir.exists():
                        shutil.rmtree(venv_dir)
                    vproc = subprocess.run([uv_bin, "venv", str(venv_dir)])
                if vproc.returncode != 0:
                    raise DriverError("Failed to create isolated venv for google-colab-cli via uv.")
                proc = subprocess.run(
                    [
                        uv_bin,
                        "pip",
                        "install",
                        "--python",
                        str(venv_python),
                        "--require-hashes",
                        "--no-deps",
                        "-r",
                        str(lockfile),
                    ]
                )
                if proc.returncode != 0:
                    raise DriverError("Failed to install hash-pinned google-colab-cli via uv.")
            else:
                py_bin = shutil.which("python3")
                if not py_bin:
                    raise DriverError("Neither `uv` nor `python3` is available to install google-colab-cli.")
                print("Installing hash-pinned google-colab-cli via pip...")
                vproc = subprocess.run([py_bin, "-m", "venv", str(venv_dir)])
                if vproc.returncode != 0:
                    raise DriverError("Failed to create isolated venv for google-colab-cli.")
                proc = subprocess.run(
                    [
                        str(venv_python),
                        "-m",
                        "pip",
                        "install",
                        "--require-hashes",
                        "--no-deps",
                        "-r",
                        str(lockfile),
                    ]
                )
                if proc.returncode != 0:
                    raise DriverError("Failed to install hash-pinned google-colab-cli via pip.")

            venv_bin = venv_dir / "bin" / "colab"
            if not venv_bin.is_file():
                raise DriverError("google-colab-cli installed, but `colab` binary was not found in the isolated venv.")
            self._venv_stamp_path().write_text(expected_sha + "\n", encoding="utf-8")
            return str(venv_bin)
        except Exception:
            if venv_dir.exists():
                shutil.rmtree(venv_dir, ignore_errors=True)
            raise

    def is_authenticated(self) -> bool:
        ok, _ = self.is_available()
        if not ok:
            return False
        proc = self._run(["usage"], timeout=20)
        if proc.returncode != 0:
            return False
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        if any(tok in combined for tok in ("not logged in", "unauthorized", "login required", "authenticate")):
            return False
        return True

    def login(self) -> None:
        binary = self.ensure_installed()
        # Interactive OAuth2 flow stored in OS keyring by google-colab-cli.
        proc = subprocess.run([binary, "--auth=oauth2", "usage"])
        if proc.returncode != 0:
            raise DriverError("Google Colab authentication failed or was cancelled.")

    def usage(self) -> UsageSnapshot:
        ok, reason = self.is_available()
        if not ok:
            return UsageSnapshot(provider=self.id, authenticated=False, error=reason)
        proc = self._run(["usage"], timeout=30)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Failed to query Colab usage").strip()
            auth_failed = any(
                tok in err.lower()
                for tok in ("not logged in", "unauthorized", "login", "credentials", "oauth")
            )
            return UsageSnapshot(
                provider=self.id,
                authenticated=not auth_failed,
                error=err,
            )
        sess_proc = self._run(["sessions"], timeout=20)
        sessions_text = sess_proc.stdout if sess_proc.returncode == 0 else ""
        snap = parse_colab_usage_output(proc.stdout, sessions_text)
        colab_log = Path.home() / ".config" / "colab-cli" / "colab.log"
        if colab_log.is_file():
            try:
                tail = colab_log.read_text(encoding="utf-8", errors="replace")[-16384:]
                snap.eligible_gpus = parse_eligible_gpus_from_log(tail)
            except OSError:
                pass
        return snap

    def _interruptible_sleep(self, seconds: float, should_cancel: Callable[[], bool] | None) -> bool:
        """Sleep up to `seconds` in short slices; return True if cancelled."""
        remaining = float(seconds)
        while remaining > 0:
            if should_cancel and should_cancel():
                return True
            step = min(1.0, remaining)
            time.sleep(step)
            remaining -= step
        return bool(should_cancel and should_cancel())

    def provision(
        self,
        gpu: str,
        recipe_id: str,
        on_progress: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> SessionHandle:
        ok, reason = self.is_available()
        if not ok:
            raise DriverError(reason)

        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        log_path = self.log_dir / f"{recipe_id}.log"
        session_name = f"omarchy-{recipe_id}-{int(time.time())}"
        last_error = ""
        attempts = len(self.retry_delays) + 1

        def _append_log(msg: str) -> None:
            try:
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(msg)
            except OSError:
                pass

        _append_log(f"\n=== Provisioning {recipe_id} on Colab {gpu} at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

        uncertain_session = False
        cancelled = False
        for attempt in range(attempts):
            if should_cancel and should_cancel():
                cancelled = True
                break
            if on_progress:
                detail = f"Allocating Colab {gpu}" if attempt == 0 else f"Retrying Colab {gpu} ({attempt + 1}/{attempts})"
                on_progress("allocating", 0.05 + 0.03 * attempt, detail)

            try:
                proc = self._run(
                    ["new", "-s", session_name, "--gpu", gpu],
                    timeout=self.provision_timeout_s,
                    extra_env={"COLAB_CLI_ASSIGN_RETRIES": "0"},
                )
            except DriverError as exc:
                uncertain_session = True
                last_error = str(exc)
                _append_log(f"[attempt {attempt + 1}/{attempts}] {last_error}\n")
                if attempt < len(self.retry_delays):
                    if self._interruptible_sleep(self.retry_delays[attempt], should_cancel):
                        cancelled = True
                        break
                    continue
                break

            log_chunk = f"[attempt {attempt + 1}/{attempts}] rc={proc.returncode}\n"
            if proc.stdout:
                log_chunk += proc.stdout + "\n"
            if proc.stderr:
                log_chunk += proc.stderr + "\n"
            _append_log(log_chunk)

            if proc.returncode == 0:
                combined = (proc.stdout or "").strip()
                # Always use the exact session_name passed to `colab new -s <name>`.
                return SessionHandle(
                    provider=self.id,
                    session_id=session_name,
                    gpu=gpu,
                    recipe_id=recipe_id,
                    remote_port=0,
                    local_port=0,
                    started_ms=int(time.time() * 1000),
                    log_path=str(log_path),
                    meta={"create_output": combined},
                )

            last_error = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            if attempt < len(self.retry_delays) and is_transient_colab_error(last_error):
                if self._interruptible_sleep(self.retry_delays[attempt], should_cancel):
                    cancelled = True
                    break
                continue
            break

        msg = "Allocation cancelled." if cancelled else summarize_colab_error(last_error, gpu)
        err = DriverError(
            msg,
            capacity=(not cancelled and not uncertain_session and is_transient_colab_error(last_error)),
            cancelled=cancelled,
        )
        if uncertain_session:
            try:
                self.stop(session_name)
            except Exception:
                err.uncertain_session_id = session_name
                err.capacity = False
        raise err

    def ensure_ssh_key(self) -> Path:
        """Create a dedicated passphrase-less ed25519 key for ephemeral cloud GPU tunnels."""
        key_dir = (
            Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
            / "omarchy"
            / "cloud-models"
        )
        key_path = key_dir / "id_ed25519"
        pub_path = key_dir / "id_ed25519.pub"
        if key_path.is_file() and pub_path.is_file():
            return key_path

        key_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "omarchy-cloud-ai", "-f", str(key_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise DriverError(f"Failed to generate SSH key: {(proc.stderr or proc.stdout).strip()}")
        os.chmod(key_path, 0o600)
        return key_path

    def _bin_cache_path(self, runtime_id: str, gpu: str) -> Path:
        cache_dir = (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "omarchy"
            / "cloud-models"
            / "bins"
        )
        safe_rt = re.sub(r"[^A-Za-z0-9_.-]+", "_", runtime_id)
        safe_gpu = re.sub(r"[^A-Za-z0-9_.-]+", "_", gpu.upper())
        return cache_dir / f"{safe_rt}-{safe_gpu}.tar.gz"

    def _ssh_base_cmd(self, session_id: str, key_path: Path) -> list[str]:
        binary = self._require_cli()
        proxy_cmd = shlex.join([binary, "ssh", "--proxy-mode", "-s", session_id, "-i", str(key_path)])
        return [
            "ssh",
            "-F",
            "/dev/null",
            "-i",
            str(key_path),
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=6",
            "-o",
            "ConnectTimeout=25",
            "root@colab",
        ]

    def _upload_cached_bin(self, session: SessionHandle, key_path: Path, runtime_id: str, remote_bin: str, log_file: Path) -> bool:
        archive = self._bin_cache_path(runtime_id, session.gpu)
        if not archive.is_file():
            return False
        remote_dir = str(Path(remote_bin).parent)
        cmd = self._ssh_base_cmd(session.session_id, key_path) + [
            f"mkdir -p {shlex.quote(remote_dir)} && tar xzf - -C {shlex.quote(remote_dir)} && chmod +x {shlex.quote(remote_bin)}"
        ]
        with log_file.open("a", encoding="utf-8") as lf, archive.open("rb") as af:
            lf.write(f"\n--- Uploading cached binary {archive.name} -> {remote_bin} ---\n")
            proc = subprocess.run(cmd, stdin=af, stdout=lf, stderr=subprocess.STDOUT, timeout=180)
        return proc.returncode == 0

    def _download_cached_bin(self, session: SessionHandle, key_path: Path, runtime_id: str, remote_bin: str, log_file: Path) -> bool:
        archive = self._bin_cache_path(runtime_id, session.gpu)
        if archive.is_file():
            return True
        archive.parent.mkdir(parents=True, exist_ok=True)
        remote_dir = str(Path(remote_bin).parent)
        remote_name = Path(remote_bin).name
        cmd = self._ssh_base_cmd(session.session_id, key_path) + [
            f"tar czf - -C {shlex.quote(remote_dir)} {shlex.quote(remote_name)}"
        ]
        tmp = archive.with_suffix(".tmp")
        with log_file.open("a", encoding="utf-8") as lf, tmp.open("wb") as tf:
            lf.write(f"\n--- Caching compiled binary {remote_bin} -> {archive.name} ---\n")
            proc = subprocess.run(cmd, stdout=tf, stderr=lf, timeout=180)
        if proc.returncode == 0 and tmp.stat().st_size > 1024:
            os.replace(tmp, archive)
            return True
        try:
            tmp.unlink()
        except OSError:
            pass
        return False

    def bootstrap(
        self,
        session: SessionHandle,
        runtime: dict[str, Any],
        recipe: dict[str, Any],
        api_key: str,
        on_progress: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        """Execute the runtime bootstrap script on the allocated Colab runtime via `colab ssh -- bash`."""
        bootstrap_script = str(runtime.get("bootstrap_script") or "").strip()
        if not bootstrap_script:
            raise DriverError(f"Runtime {runtime.get('id', '?')} has no bootstrap_script")

        remote_port = int(runtime.get("port", 18100))
        session.remote_port = remote_port

        idle_stop_s = max(300, int(recipe.get("_idle_stop_minutes") or 15) * 60)
        env_vars = {
            "OMARCHY_CLOUD_RECIPE": session.recipe_id,
            "OMARCHY_CLOUD_PORT": str(remote_port),
            "OMARCHY_CLOUD_API_KEY": api_key,
            "OMARCHY_CLOUD_IDLE_STOP_SECONDS": str(idle_stop_s),
            "OMARCHY_CLOUD_ARTIFACTS_JSON": json.dumps(recipe.get("artifacts", [])),
            "OMARCHY_CLOUD_SERVER_ARGS": shlex.join(
                [str(a) for a in (recipe.get("server", {}).get("args") or [])]
            ),
        }
        key_env = (runtime.get("inputs") or {}).get("key", {}).get("env")
        if key_env:
            env_vars[str(key_env)] = api_key

        remote_watchdog = r"""
# Best-effort sshd ClientAliveInterval so suspended clients drop within ~60s.
if [ -d /etc/ssh/sshd_config.d ] && command -v sshd >/dev/null 2>&1; then
  if printf 'ClientAliveInterval 15\nClientAliveCountMax 4\n' > /etc/ssh/sshd_config.d/99-omarchy.conf 2>/dev/null \
     && sshd -t >/dev/null 2>&1; then
    SSHD_MASTER="$(awk '$4 == 1 && $2 ~ /^\(sshd\)$/ {print $1}' /proc/[0-9]*/stat 2>/dev/null | head -n1 || true)"
    [ -z "$SSHD_MASTER" ] && SSHD_MASTER="$(pgrep -o -x sshd 2>/dev/null || true)"
    if [ -n "$SSHD_MASTER" ]; then
      kill -HUP "$SSHD_MASTER" 2>/dev/null || echo "[omarchy] Note: sshd HUP skipped on Colab" >&2
    fi
  else
    rm -f /etc/ssh/sshd_config.d/99-omarchy.conf 2>/dev/null || true
    echo "[omarchy] Note: sshd ClientAliveInterval not supported on this Colab runtime" >&2
  fi
fi
# Remote dead-man's-switch: if the client SSH tunnel disappears for longer than
# OMARCHY_CLOUD_IDLE_STOP_SECONDS (e.g. laptop suspended/crashed/offline),
# unassign this Colab runtime via Colab's own TBE runtime server to stop CU billing.
mkdir -p /content/omarchy-cloud
chmod 700 /content/omarchy-cloud
cat <<'OMARCHY_WD' > /content/omarchy-cloud/remote-watchdog.sh
#!/usr/bin/env bash
LIMIT="${1:-900}"
TBE_ADDR="${TBE_RUNTIME_ADDR:-}"
if [ -z "$TBE_ADDR" ]; then
  TBE_ADDR="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | grep -m1 '^TBE_RUNTIME_ADDR=' | cut -d= -f2- || true)"
fi
if [ -z "$TBE_ADDR" ]; then
  TBE_ADDR="$(grep -a -h -m1 '^TBE_RUNTIME_ADDR=' /proc/[0-9]*/environ 2>/dev/null | head -n1 | cut -d= -f2- || true)"
fi
TBE_ADDR="${TBE_ADDR:-172.28.0.1:8011}"
PREV_RCHAR=""
ABSENT=0
while true; do
  sleep 30
  PIDS="$(pgrep -f '^sshd(-session)?:[[:space:]]+[a-zA-Z0-9._-]+(@(notty|pts)|[[:space:]]*$)' 2>/dev/null || true)"
  ALIVE=0
  if [ -n "$PIDS" ]; then
    CUR_RCHAR=0
    READABLE=0
    for p in $PIDS; do
      if [ -r "/proc/$p/io" ]; then
        val="$(awk '/^rchar:/ {print $2; exit}' "/proc/$p/io" 2>/dev/null || true)"
        if [ -n "$val" ]; then
          CUR_RCHAR=$((CUR_RCHAR + val))
          READABLE=1
        fi
      fi
    done
    # Require advancing sshd read bytes (driven by client ServerAliveInterval=15)
    # so a half-open orphan sshd left behind by a suspended laptop cannot keep
    # resetting the dead-man's-switch.
    if [ "$READABLE" -eq 0 ]; then
      ALIVE=1
    elif [ -z "$PREV_RCHAR" ] || [ "$CUR_RCHAR" -gt "$PREV_RCHAR" ]; then
      ALIVE=1
    fi
    PREV_RCHAR="$CUR_RCHAR"
  else
    PREV_RCHAR=""
  fi
  if [ "$ALIVE" -eq 1 ]; then
    ABSENT=0
  else
    ABSENT=$((ABSENT + 30))
    if [ "$ABSENT" -ge "$LIMIT" ]; then
      echo "[$(date -Is)] remote-watchdog: no live SSH traffic for ${ABSENT}s (limit=${LIMIT}s); unassigning via ${TBE_ADDR}" >&2
      if python3 -c 'import sys, urllib.request; resp = urllib.request.urlopen(urllib.request.Request(f"http://{sys.argv[1]}/unassign", data=b"", method="POST"), timeout=10); sys.exit(0 if 200 <= resp.status < 300 else 1)' "$TBE_ADDR"; then
        exit 0
      fi
    fi
  fi
done
OMARCHY_WD
chmod 700 /content/omarchy-cloud/remote-watchdog.sh
pkill -f '/content/omarchy-cloud/remote-watchdog.sh' 2>/dev/null || true
nohup /content/omarchy-cloud/remote-watchdog.sh "${OMARCHY_CLOUD_IDLE_STOP_SECONDS}" >> /content/omarchy-cloud/remote-watchdog.log 2>&1 < /dev/null &
"""

        exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env_vars.items())
        full_script = f"#!/usr/bin/env bash\nset -euo pipefail\n{exports}\n{remote_watchdog}\n{bootstrap_script}\n"

        if on_progress:
            on_progress("downloading", 0.2, "Bootstrapping runtime and downloading weights")

        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = Path(session.log_path or (self.log_dir / f"{session.recipe_id}.log"))
        key_path = self.ensure_ssh_key()
        runtime_id = str(runtime.get("id") or "")
        cache_bin = str(runtime.get("cache_bin") or "").strip()
        if cache_bin and runtime_id:
            if on_progress:
                on_progress("downloading", 0.15, "Checking local compiled binary cache")
            try:
                self._upload_cached_bin(session, key_path, runtime_id, cache_bin, log_file)
            except Exception:
                pass

        if on_progress:
            on_progress("downloading", 0.25, "Bootstrapping runtime and downloading weights")

        ssh_cmd = self._ssh_base_cmd(session.session_id, key_path) + ["bash"]

        max_attempts = 5
        rc = 1
        last_ssh_busy = False
        for attempt in range(1, max_attempts + 1):
            if should_cancel and should_cancel():
                raise DriverError("Bootstrap cancelled.", cancelled=True)
            start_offset = log_file.stat().st_size if log_file.exists() else 0
            with log_file.open("a", encoding="utf-8") as lf:
                lf.write(f"\n--- Bootstrap attempt {attempt}/{max_attempts} at {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
                lf.flush()
                try:
                    rc = run_cancelable_ssh(
                        ssh_cmd,
                        full_script,
                        lf,
                        timeout_s=1800.0,
                        should_cancel=should_cancel,
                    )
                except subprocess.TimeoutExpired as exc:
                    lf.write("\n--- Bootstrap timed out after 1800s ---\n")
                    raise DriverError("Bootstrap timed out on Colab — click for logs") from exc
            if rc == 0 or rc == 42:
                break

            attempt_out = ""
            try:
                with log_file.open("r", encoding="utf-8", errors="replace") as lf_read:
                    lf_read.seek(start_offset)
                    attempt_out = lf_read.read().lower()
            except OSError:
                pass

            last_ssh_busy = (
                "already-active ssh session" in attempt_out
                or bool(re.search(r"\b429\b", attempt_out))
            )
            broken_pipe = "broken pipe" in attempt_out or "closed by remote host" in attempt_out

            if attempt < max_attempts:
                if last_ssh_busy or broken_pipe:
                    idx = min(attempt - 1, len(self.bootstrap_429_delays) - 1)
                    wait_s = self.bootstrap_429_delays[idx]
                    if on_progress:
                        on_progress(
                            "downloading",
                            0.25,
                            f"Colab SSH reset — retrying in {wait_s}s ({attempt + 1}/{max_attempts})",
                        )
                else:
                    wait_s = attempt * 5
                if self._interruptible_sleep(wait_s, should_cancel):
                    raise DriverError("Bootstrap cancelled.", cancelled=True)

        if rc != 0:
            if last_ssh_busy:
                raise DriverError("Colab SSH session busy (429) — click for logs")
            raise DriverError(f"Bootstrap failed on Colab (exit {rc}) — click for logs")

        if cache_bin and runtime_id:
            try:
                self._download_cached_bin(session, key_path, runtime_id, cache_bin, log_file)
            except Exception:
                pass

        if on_progress:
            on_progress("starting", 0.9, "Server healthy on remote GPU")

    def open_tunnel(
        self,
        session: SessionHandle,
        remote_port: int,
        local_port: int,
    ) -> TunnelHandle:
        """Open a persistent SSH port-forward to 127.0.0.1:local_port via `colab ssh --proxy-mode`."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = Path(session.log_path or (self.log_dir / f"{session.recipe_id}.log"))
        key_path = self.ensure_ssh_key()
        binary = self._require_cli()
        proxy_cmd = shlex.join([binary, "ssh", "--proxy-mode", "-s", session.session_id, "-i", str(key_path)])
        ssh_args = [
            "ssh",
            "-F",
            "/dev/null",
            "-N",
            "-i",
            str(key_path),
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=25",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            "root@colab",
        ]
        status_cmd = shlex.join([binary, "status", "-s", session.session_id])
        session_tag = f"[{session.session_id}]"
        # Auto-reconnecting wrapper for transient Colab WebSocket drops, guarded by
        # `colab status -s <session>` so a disappeared GPU runtime exits the tunnel
        # instead of letting `colab ssh --proxy-mode` auto-create an empty CPU VM.
        loop_script = (
            "trap 'exit 0' TERM INT; "
            "while true; do "
            f"out=$({status_cmd} 2>&1); rc=$?; "
            'if [ "$rc" -eq 0 ]; then '
            f'case "$out" in *{shlex.quote(session_tag)}*) ;; '
            "*) echo '[omarchy] Colab session ended on server; stopping tunnel.'; exit 1 ;; esac; "
            "else sleep 5; continue; fi; "
            f"{shlex.join(ssh_args)}; "
            "sleep 2; "
            "done"
        )
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(f"\n--- Tunnel started: 127.0.0.1:{local_port} -> remote:{remote_port} ---\n")
            proc = subprocess.Popen(
                ["bash", "-c", loop_script],
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        deadline = time.monotonic() + self.tunnel_wait_timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise DriverError(f"Colab SSH tunnel exited early (code {proc.returncode})")
            try:
                with socket.create_connection(("127.0.0.1", int(local_port)), timeout=1.0):
                    session.tunnel_pid = proc.pid
                    return TunnelHandle(local_port=local_port, remote_port=remote_port, pid=proc.pid)
            except OSError:
                time.sleep(0.25)

        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
        raise DriverError(f"Timed out opening Colab SSH tunnel on 127.0.0.1:{local_port}")

    def status(self, session_id: str) -> str:
        ok, _ = self.is_available()
        if not ok:
            return "inactive"
        proc = self._run(["status", "-s", session_id], timeout=20)
        if proc.returncode != 0:
            return "inactive"
        text = _strip_colab_notice_lines(proc.stdout or "").lower()
        if any(tok in text for tok in ("running", "active", "connected", "ready")):
            return "active"
        if any(tok in text for tok in ("starting", "allocating", "connecting", "pending")):
            return "activating"
        if any(tok in text for tok in ("failed", "error")):
            return "failed"
        return "inactive"

    def stop(self, session_id: str) -> None:
        ok, reason = self.is_available()
        if not ok:
            raise DriverError(reason or "google-colab-cli is not available to stop the remote session.")
        transient_tokens = (
            "aborted",
            "name resolution",
            "temporary failure",
            "connectionerror",
            "max retries exceeded",
            "timed out",
        )
        delays = (0.0, *self.stop_retry_delays)
        last_detail = ""
        last_rc = 1
        for attempt_idx, delay in enumerate(delays):
            if delay > 0:
                time.sleep(delay)
            proc = self._run(["stop", "-s", session_id], timeout=60)
            if proc.returncode == 0:
                return
            combined = f"{proc.stderr or ''}\n{proc.stdout or ''}".lower()
            if any(tok in combined for tok in ("not found", "does not exist", "no such session", "already stopped")):
                return
            last_rc = proc.returncode
            last_detail = summarize_colab_error(proc.stderr or proc.stdout or "", "")
            is_transient = any(tok in combined for tok in transient_tokens)
            if not is_transient or attempt_idx == len(delays) - 1:
                break
        raise DriverError(last_detail or f"Failed to stop Colab session {session_id} (exit {last_rc})")

    def logs(self, session_id: str, lines: int = 100) -> str:
        # Prefer local captured bootstrap/tunnel log matching session_id or recipe.
        if self.log_dir.is_dir():
            candidates = sorted(self.log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
            for path in candidates:
                if session_id in path.stem or path.stem in session_id:
                    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
                    return "\n".join(content[-lines:])
            if candidates:
                content = candidates[0].read_text(encoding="utf-8", errors="replace").splitlines()
                return "\n".join(content[-lines:])
        return ""
