"""RunPod cloud GPU driver using stdlib HTTPS against RunPod REST API v2 (zero external CLI)."""

from __future__ import annotations

import getpass
import json
import os
import secrets
import shlex
import socket
import stat
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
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

API_BASE_URL = "https://api.runpod.io"
DEFAULT_TIMEOUT_S = 20
DEFAULT_POD_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
DEFAULT_CONTAINER_DISK_GB = 120
# RunPod REST API v2 reports status="RUNNING" immediately (~1.5s) before image pull finishes
# and ssh.direct appears. Healthy pods expose ssh.direct in 4-30s; cap at 90s so NAT-only or
# wedged Community hosts fail fast, clean up, and fall back to Secure Cloud / next GPU target.
PROVISION_POLL_TIMEOUT_S = 90
SSH_READY_TIMEOUT_S = 45
CREATE_RECONCILE_WINDOW_S = 60
CREATE_RECONCILE_INTERVAL_S = 5.0


def _config_dir() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "omarchy" / "cloud-models"


def _state_dir() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return base / "omarchy" / "cloud-models"


def _cache_root() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "omarchy"


def _append_log(log_path: Path, text: str) -> None:
    """Best-effort diagnostic log write; never abort provisioning or lose a created Pod ID."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(text)
    except OSError:
        pass


def key_file_path() -> Path:
    return _config_dir() / "runpod.key"


_NON_CAPACITY_TOKENS = (
    "balance",
    "credit",
    "fund",
    "billing",
    "payment",
    "quota",
    "limit",
    "unauthorized",
    "forbidden",
    "invalid",
    "not found",
    "unknown",
)

_CAPACITY_TOKENS = (
    # Verified live against RunPod REST API v2 (HTTP 400):
    # "There are no longer any instances available with the requested specifications."
    "no longer any instances available",
    "instances available",
    "no available",
    "not available",
    "out of stock",
    "no resources",
    "no machines",
    "no instances",
    "no capacity",
    "insufficient capacity",
    "insufficient stock",
    "supply",
    "currently unavailable",
    "temporarily unavailable",
)


def _is_runpod_capacity_error(detail: str) -> bool:
    low = (detail or "").lower()
    if any(tok in low for tok in _NON_CAPACITY_TOKENS):
        return False
    return any(tok in low for tok in _CAPACITY_TOKENS)


class RunPodDriver(CloudDriver):
    id = "runpod"
    display_name = "RunPod"
    cost_unit = "USD/h"
    supports_api_key_login = True
    supports_cloud_tiers = True

    def __init__(
        self,
        base_url: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        pod_image: str = DEFAULT_POD_IMAGE,
        poll_interval_s: float = 3.0,
        poll_timeout_s: float = PROVISION_POLL_TIMEOUT_S,
        ssh_ready_timeout_s: float = SSH_READY_TIMEOUT_S,
        create_reconcile_window_s: float = CREATE_RECONCILE_WINDOW_S,
        create_reconcile_interval_s: float = CREATE_RECONCILE_INTERVAL_S,
        bootstrap_retry_delays: tuple[float, ...] = (5.0, 10.0, 15.0),
        allowed_tiers: tuple[str, ...] | None = None,
    ) -> None:
        resolved_base = base_url
        if not resolved_base:
            env_base = os.environ.get("OMARCHY_RUNPOD_API_BASE", "").strip()
            if env_base:
                parsed = urllib.parse.urlparse(env_base)
                if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"):
                    resolved_base = env_base
        self.base_url = (resolved_base or API_BASE_URL).rstrip("/")
        self.timeout_s = timeout_s
        self.pod_image = pod_image
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.poll_timeout_s = max(0.05, float(poll_timeout_s))
        self.ssh_ready_timeout_s = max(0.05, float(ssh_ready_timeout_s))
        self.create_reconcile_window_s = max(0.05, float(create_reconcile_window_s))
        self.create_reconcile_interval_s = max(0.01, float(create_reconcile_interval_s))
        self.bootstrap_retry_delays = tuple(float(d) for d in bootstrap_retry_delays)
        self.allowed_tiers = (
            tuple(str(t).strip().upper() for t in allowed_tiers if str(t).strip())
            if allowed_tiers is not None
            else None
        )
        self.log_dir = _state_dir() / "logs"
        self._gpu_cache: tuple[float, list[dict[str, Any]]] | None = None

    def _load_api_key(self) -> str:
        env_key = os.environ.get("RUNPOD_API_KEY", "").strip()
        if env_key:
            return env_key
        path = key_file_path()
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
        return ""

    def _save_api_key(self, api_key: str) -> Path:
        key = str(api_key or "").strip()
        if not key:
            raise DriverError("RunPod API key cannot be empty.")
        path = key_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".key.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(key + "\n")
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.replace(tmp, path)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        return path

    def ensure_ssh_key(self) -> tuple[Path, str]:
        """Ensure our dedicated passphrase-less ed25519 key exists (never offering personal ~/.ssh keys)."""
        key_dir = _config_dir()
        key_dir.mkdir(parents=True, exist_ok=True)
        key_path = key_dir / "id_ed25519"
        pub_path = key_dir / "id_ed25519.pub"
        if not key_path.is_file():
            proc = subprocess.run(
                ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path), "-C", "omarchy-cloud-models"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise DriverError(f"Failed to generate SSH key: {(proc.stderr or proc.stdout).strip()}")
        os.chmod(key_path, 0o600)
        if not pub_path.is_file():
            proc = subprocess.run(
                ["ssh-keygen", "-y", "-f", str(key_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                raise DriverError(f"Failed to derive SSH public key: {(proc.stderr or proc.stdout).strip()}")
            pub_path.write_text(proc.stdout.strip() + " omarchy-cloud-models\n", encoding="utf-8")
        pub_text = pub_path.read_text(encoding="utf-8").strip()
        if not pub_text:
            raise DriverError("Dedicated SSH public key is empty.")
        return key_path, pub_text

    def _clear_known_host(self, host: str, port: int) -> None:
        kh = self._known_hosts_path()
        if not kh.is_file():
            return
        target = f"[{host}]:{int(port)}" if int(port) != 22 else host
        subprocess.run(
            ["ssh-keygen", "-R", target, "-f", str(kh)],
            capture_output=True,
            text=True,
            check=False,
        )

    def _known_hosts_path(self) -> Path:
        sdir = _state_dir()
        sdir.mkdir(parents=True, exist_ok=True)
        return sdir / "known_hosts"

    def _ssh_base_args(self, key_path: Path, host: str, port: int, user: str) -> list[str]:
        return [
            "ssh",
            "-F",
            "/dev/null",
            "-i",
            str(key_path),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self._known_hosts_path()}",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-p",
            str(int(port)),
            f"{user}@{host}",
        ]

    def _request(
        self,
        method: str,
        path: str,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        api_key: str | None = None,
    ) -> Any:
        token = (api_key if api_key is not None else self._load_api_key()).strip()
        if not token:
            raise DriverError("Not signed in to RunPod (missing API key).")

        url = f"{self.base_url}{path}"
        if query:
            qs = urllib.parse.urlencode(
                [(k, str(v)) for k, v in query.items() if v is not None],
                doseq=True,
            )
            if qs:
                url = f"{url}?{qs}"

        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "agents-cloud/0.3",
        }
        data: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")

        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                err_raw = exc.read().decode("utf-8", errors="replace").strip()
                if err_raw:
                    try:
                        err_json = json.loads(err_raw)
                        if isinstance(err_json, dict):
                            detail = str(
                                err_json.get("detail")
                                or err_json.get("message")
                                or err_json.get("error")
                                or err_raw
                            )
                        else:
                            detail = err_raw
                    except json.JSONDecodeError:
                        detail = err_raw
            except Exception:
                pass
            if exc.code == 401:
                raise DriverError("RunPod API key rejected (unauthorized).", http_status=401) from exc
            if exc.code == 403:
                raise DriverError(
                    f"RunPod API key missing permission: {detail or 'forbidden'}",
                    http_status=403,
                ) from exc
            raise DriverError(
                f"RunPod API HTTP {exc.code}: {detail or exc.reason}",
                http_status=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            raise DriverError(f"Unable to reach RunPod API: {exc.reason}", http_status=None) from exc
        except OSError as exc:
            raise DriverError(f"RunPod API network error: {exc}", http_status=None) from exc

        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DriverError("RunPod API returned invalid JSON.") from exc

    def is_available(self) -> tuple[bool, str]:
        return True, ""

    def is_authenticated(self) -> bool:
        return bool(self._load_api_key())

    def login(self, api_key: str | None = None) -> None:
        key = str(api_key or "").strip()
        if not key:
            key = getpass.getpass("RunPod API key: ").strip()
        if not key:
            raise DriverError("RunPod API key is required.")
        account = self._request("GET", "/v2/account", api_key=key)
        if not isinstance(account, dict) or not account.get("id"):
            raise DriverError("RunPod API key did not return a valid account.")
        self._save_api_key(key)

    def logout(self) -> None:
        for path in (
            key_file_path(),
            _cache_root() / "agents" / "runpod-balance.json",
            _cache_root() / "cloud-models" / "gpus" / "runpod.json",
        ):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def usage(self) -> UsageSnapshot:
        if not self._load_api_key():
            return UsageSnapshot(
                provider=self.id,
                authenticated=False,
                unit="USD",
                error="Not signed in to RunPod",
            )
        try:
            bal = self._request("GET", "/v2/billing/balance")
        except DriverError as exc:
            msg = str(exc)
            unauth = "unauthorized" in msg.lower() or "missing api key" in msg.lower()
            return UsageSnapshot(
                provider=self.id,
                authenticated=not unauth,
                unit="USD",
                error=msg,
            )

        remaining: float | None = None
        if isinstance(bal, dict) and isinstance(bal.get("balanceAmount"), (int, float)):
            remaining = float(bal["balanceAmount"])

        active_sessions: list[dict[str, Any]] = []
        burn_rate = 0.0
        try:
            pods_resp = self._request("GET", "/v2/pods")
            pods = pods_resp.get("pods") if isinstance(pods_resp, dict) else []
            if isinstance(pods, list):
                for pod in pods:
                    if not isinstance(pod, dict):
                        continue
                    if str(pod.get("status") or "").upper() != "RUNNING":
                        continue
                    gpu_cfg = pod.get("gpu") if isinstance(pod.get("gpu"), dict) else {}
                    cost_val = pod.get("cost")
                    if isinstance(cost_val, (int, float)):
                        burn_rate += float(cost_val)
                    active_sessions.append(
                        {
                            "id": str(pod.get("id") or ""),
                            "name": str(pod.get("name") or ""),
                            "gpu": str(gpu_cfg.get("id") or gpu_cfg.get("type") or ""),
                            "cost_per_hr": cost_val,
                        }
                    )
        except DriverError:
            pass

        return UsageSnapshot(
            provider=self.id,
            authenticated=True,
            remaining=remaining,
            burn_rate_per_hour=round(burn_rate, 4) if burn_rate > 0 else 0.0,
            unit="USD",
            active_sessions=active_sessions,
            raw=json.dumps(bal) if isinstance(bal, dict) else "",
        )

    def list_gpus(self, *, use_cache: bool = False) -> list[dict[str, Any]]:
        """Query live RunPod GPU catalog, pricing, and pod availability via REST API v2."""
        if use_cache and self._gpu_cache is not None and (time.monotonic() - self._gpu_cache[0]) < 60.0:
            return list(self._gpu_cache[1])
        resp = self._request(
            "GET",
            "/v2/catalog/gpus",
            query={"include": "AVAILABILITY", "product": "POD", "count": 1},
        )
        raw_gpus = resp.get("gpus") if isinstance(resp, dict) else []
        out: list[dict[str, Any]] = []
        if not isinstance(raw_gpus, list):
            return out
        for g in raw_gpus:
            if not isinstance(g, dict):
                continue
            price = g.get("price") if isinstance(g.get("price"), dict) else {}
            sec_price = price.get("secure")
            com_price = price.get("community")
            avail = str(g.get("availability") or "")
            cuda_vers = [
                str(c.get("version"))
                for c in (g.get("cudaVersions") or [])
                if isinstance(c, dict) and c.get("version")
            ]
            out.append(
                {
                    "id": str(g.get("id") or ""),
                    "display_name": str(g.get("name") or g.get("id") or ""),
                    "manufacturer": str(g.get("manufacturer") or ""),
                    "memory_gb": int(g.get("memory") or 0),
                    "secure_cloud": bool(g.get("secure")),
                    "community_cloud": bool(g.get("community")),
                    "secure_price": float(sec_price) if isinstance(sec_price, (int, float)) else None,
                    "community_price": float(com_price) if isinstance(com_price, (int, float)) else None,
                    "stock_status": avail,
                    "min_vcpu": g.get("minVcpuCount"),
                    "min_ram_gb": g.get("minRam"),
                    "cuda_versions": cuda_vers,
                }
            )
        out.sort(
            key=lambda item: (
                item["memory_gb"],
                min(
                    p
                    for p in (item["community_price"], item["secure_price"])
                    if isinstance(p, (int, float)) and p > 0
                )
                if any(isinstance(p, (int, float)) and p > 0 for p in (item["community_price"], item["secure_price"]))
                else 999.0,
                item["display_name"],
            )
        )
        self._gpu_cache = (time.monotonic(), list(out))
        return out

    def _find_gpu_entry(self, gpu: str, *, use_cache: bool = True) -> dict[str, Any] | None:
        target = str(gpu or "").strip().lower()
        if not target:
            return None
        for g in self.list_gpus(use_cache=use_cache):
            if target in (g["id"].lower(), g["display_name"].lower()):
                return g
        return None

    def check_availability(
        self,
        gpu: str,
        allowed_tiers: tuple[str, ...] | None = None,
        *,
        use_cache: bool = False,
    ) -> bool | None:
        try:
            entry = self._find_gpu_entry(gpu, use_cache=use_cache)
        except DriverError:
            return None
        if not entry:
            # Unknown GPU returns None so allocator calls provision() and fails fast instead of waiting 30m.
            return None
        eff_tiers = (
            tuple(str(t).strip().upper() for t in allowed_tiers if str(t).strip())
            if allowed_tiers is not None
            else self.allowed_tiers
        )
        if eff_tiers is not None:
            tier_ok = (
                ("SECURE" in eff_tiers and entry.get("secure_cloud"))
                or ("COMMUNITY" in eff_tiers and entry.get("community_cloud"))
            )
            if not tier_ok:
                return False
        stock = entry["stock_status"].strip().upper()
        if stock == "NONE":
            return False
        if not stock:
            return None
        return True

    def _find_pods_by_name(self, pod_name: str) -> list[str]:
        pods_resp = self._request("GET", "/v2/pods")
        pods = pods_resp.get("pods") if isinstance(pods_resp, dict) else []
        if not isinstance(pods, list):
            return []
        found: list[str] = []
        for pod in pods:
            if not isinstance(pod, dict):
                continue
            if str(pod.get("name") or "") != pod_name:
                continue
            state = str(pod.get("status") or "").upper()
            if state in ("EXITED", "TERMINATED"):
                continue
            pid = str(pod.get("id") or "").strip()
            if pid:
                found.append(pid)
        return found

    def _find_pod_by_name(self, pod_name: str) -> str | None:
        matches = self._find_pods_by_name(pod_name)
        return matches[0] if matches else None

    def _reconcile_ambiguous_create(
        self,
        pod_name: str,
        log_path: Path,
        should_cancel: Callable[[], bool] | None = None,
    ) -> str:
        """Poll GET /v2/pods for the full CREATE_RECONCILE_WINDOW_S independently of cancellation.

        Never stops reconciling early on cancellation: if a Pod appears later during the window,
        returns its ID so the caller can adopt it or terminate it cleanly; if unresolved after
        the window, retains `name:<pod_name>` in `uncertain_session_id` for durable cleanup.
        """
        deadline = time.monotonic() + self.create_reconcile_window_s
        attempt = 0
        while True:
            attempt += 1
            try:
                found = self._find_pod_by_name(pod_name)
                if found:
                    _append_log(log_path, f"[reconcile #{attempt}] adopted pod {found} for {pod_name}\n")
                    return found
            except DriverError as exc:
                _append_log(log_path, f"[reconcile #{attempt}] GET /v2/pods failed: {exc}\n")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(self.create_reconcile_interval_s, remaining))

        raise DriverError(
            f"RunPod pod creation status uncertain ({pod_name}) — pending cleanup; retry Stop or check the RunPod dashboard.",
            capacity=False,
            cancelled=bool(should_cancel and should_cancel()),
            uncertain_session_id=f"name:{pod_name}",
        )

    def _extract_direct_ssh(self, pod: dict[str, Any]) -> tuple[str, int, str] | None:
        ssh_obj = pod.get("ssh")
        if isinstance(ssh_obj, dict):
            direct = ssh_obj.get("direct")
            if isinstance(direct, dict):
                host = str(direct.get("host") or "").strip()
                port = direct.get("port")
                user = str(direct.get("username") or "root").strip() or "root"
                if host and isinstance(port, int) and port > 0:
                    return host, port, user
        runtime = pod.get("runtime")
        if isinstance(runtime, dict):
            for p in runtime.get("ports") or []:
                if not isinstance(p, dict):
                    continue
                if p.get("privatePort") == 22 and p.get("publicPort") and p.get("ip"):
                    return str(p["ip"]).strip(), int(p["publicPort"]), "root"
        return None

    def provision(
        self,
        gpu: str,
        recipe_id: str,
        on_progress: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
        allowed_tiers: tuple[str, ...] | None = None,
    ) -> SessionHandle:
        _, pub_key = self.ensure_ssh_key()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{recipe_id}.log"

        catalog_gpus = self.list_gpus(use_cache=True)
        target_low = str(gpu or "").strip().lower()
        entry = next(
            (g for g in catalog_gpus if target_low in (g["id"].lower(), g["display_name"].lower())),
            None,
        )
        if catalog_gpus and entry is None:
            raise DriverError(f"RunPod GPU '{gpu}' not found in the live catalog.", capacity=False)
        gpu_id = entry["id"] if entry else str(gpu)
        # Prefer Secure Cloud (enterprise datacenters, reliable direct SSH & bandwidth),
        # falling back to Community Cloud only when Secure Cloud has no stock or healthy hosts.
        tiers: list[str] = []
        if not entry or entry.get("secure_cloud"):
            tiers.append("SECURE")
        if not entry or entry.get("community_cloud"):
            tiers.append("COMMUNITY")
        if not tiers:
            tiers = ["SECURE", "COMMUNITY"]
        eff_tiers = (
            tuple(str(t).strip().upper() for t in allowed_tiers if str(t).strip())
            if allowed_tiers is not None
            else self.allowed_tiers
        )
        if eff_tiers is not None:
            tiers = [t for t in tiers if t in eff_tiers]
            if not tiers:
                raise DriverError(
                    f"RunPod {gpu} is not available on {', '.join(eff_tiers)} cloud",
                    capacity=True,
                )

        _append_log(
            log_path,
            f"\n=== Provisioning {recipe_id} on RunPod {gpu} ({gpu_id}) at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n",
        )

        last_err = ""
        saw_capacity_failure = False
        saw_host_failure = False
        for idx, tier in enumerate(tiers):
            if should_cancel and should_cancel():
                raise DriverError("Allocation cancelled.", cancelled=True, capacity=False)
            if on_progress:
                on_progress("allocating", 0.06 + 0.02 * idx, f"Allocating RunPod {gpu} ({tier.title()})")
            pod_name = f"omarchy-{recipe_id}-{int(time.time())}-{secrets.token_hex(3)}"
            payload: dict[str, Any] = {
                "name": pod_name,
                "cloud": tier,
                "image": self.pod_image,
                "gpu": {"id": gpu_id, "count": 1},
                "disk": DEFAULT_CONTAINER_DISK_GB,
                "ports": ["22/tcp"],
                "startSsh": True,
                # Inject only our dedicated public key — NEVER RUNPOD_API_KEY.
                "env": {"PUBLIC_KEY": pub_key},
            }
            pod_id = ""
            try:
                created = self._request("POST", "/v2/pods", body=payload)
            except DriverError as exc:
                last_err = str(exc)
                http_code = getattr(exc, "http_status", None)
                _append_log(log_path, f"[{tier}] create failed (http={http_code}, name={pod_name}): {last_err}\n")
                # Ambiguous transport / gateway errors: check GET /v2/pods before doing anything else.
                if http_code is None or http_code in (502, 503, 504):
                    pod_id = self._reconcile_ambiguous_create(pod_name, log_path, should_cancel=should_cancel)
                elif _is_runpod_capacity_error(last_err):
                    saw_capacity_failure = True
                    continue
                else:
                    raise DriverError(last_err, capacity=False, http_status=http_code) from exc
            else:
                if isinstance(created, dict) and created.get("id"):
                    # Immediately hand off to the post-creation cleanup guard with zero fallible ops in between.
                    pod_id = str(created["id"])
                else:
                    _append_log(log_path, f"[{tier}] unexpected 2xx create response without id ({pod_name}): {created}\n")
                    pod_id = self._reconcile_ambiguous_create(pod_name, log_path, should_cancel=should_cancel)

            # Keep cleanup / uncertain_session_id tracking active from the moment pod_id exists
            # all the way through returning the SessionHandle.
            poll_start = time.monotonic()
            deadline = poll_start + self.poll_timeout_s
            ssh_endpoint: tuple[str, int, str] | None = None
            last_logged_state: str | None = None
            logged_ssh_diag = False
            try:
                _append_log(log_path, f"[{tier}] created pod {pod_id} ({pod_name})\n")
                while time.monotonic() < deadline:
                    if should_cancel and should_cancel():
                        raise DriverError("Allocation cancelled.", cancelled=True, capacity=False)
                    pod = self._request("GET", f"/v2/pods/{urllib.parse.quote(pod_id, safe='')}")
                    state = str(pod.get("status") or "").upper() if isinstance(pod, dict) else ""
                    elapsed = int(time.monotonic() - poll_start)
                    if state != last_logged_state:
                        _append_log(log_path, f"[+{elapsed}s] {last_logged_state or 'NONE'} -> {state or 'UNKNOWN'}\n")
                        last_logged_state = state
                    if state in ("ERROR", "EXITED", "TERMINATED"):
                        raise DriverError(f"RunPod pod {pod_id} entered terminal state {state}", capacity=False)
                    if state == "RUNNING":
                        ssh_endpoint = self._extract_direct_ssh(pod)
                        if ssh_endpoint is not None:
                            _append_log(
                                log_path,
                                f"[+{elapsed}s] ssh.direct ready: {ssh_endpoint[2]}@{ssh_endpoint[0]}:{ssh_endpoint[1]}\n",
                            )
                            break
                        if not logged_ssh_diag and elapsed >= 20:
                            logged_ssh_diag = True
                            _append_log(
                                log_path,
                                f"[+{elapsed}s] waiting for ssh.direct (ssh={pod.get('ssh')!r}, publicIp={pod.get('publicIp')!r})\n",
                            )
                    if on_progress:
                        stage = "container/SSH" if state == "RUNNING" else (state or "STARTING")
                        on_progress("allocating", 0.12, f"Waiting for RunPod {gpu} ({tier.title()}) {stage} ({elapsed}s)")
                    sleep_left = self.poll_interval_s
                    while sleep_left > 0:
                        if should_cancel and should_cancel():
                            raise DriverError("Allocation cancelled.", cancelled=True, capacity=False)
                        step = min(1.0, sleep_left)
                        time.sleep(step)
                        sleep_left -= step

                if ssh_endpoint is None:
                    raise DriverError(
                        f"RunPod pod {pod_id} ({tier}) did not expose direct SSH within {int(self.poll_timeout_s)}s",
                        capacity=False,
                    )

                ssh_host, ssh_port, ssh_user = ssh_endpoint
                # Wait up to ssh_ready_timeout_s for sshd inside the freshly booted container to accept TCP.
                tcp_deadline = time.monotonic() + self.ssh_ready_timeout_s
                tcp_ready = False
                while time.monotonic() < tcp_deadline:
                    if should_cancel and should_cancel():
                        raise DriverError("Allocation cancelled.", cancelled=True, capacity=False)
                    try:
                        with socket.create_connection((ssh_host, ssh_port), timeout=5.0):
                            tcp_ready = True
                            break
                    except OSError:
                        time.sleep(min(2.0, self.poll_interval_s))
                if not tcp_ready:
                    raise DriverError(
                        f"RunPod pod {pod_id} ({tier}) SSH port {ssh_host}:{ssh_port} did not accept connections within {int(self.ssh_ready_timeout_s)}s",
                        capacity=False,
                    )

                self._clear_known_host(ssh_host, ssh_port)
                _append_log(log_path, f"Pod {pod_id} RUNNING at {ssh_user}@{ssh_host}:{ssh_port} ({tier})\n")

                actual_rate: float | None = None
                if entry:
                    cand_rate = entry.get("community_price") if tier == "COMMUNITY" else entry.get("secure_price")
                    if isinstance(cand_rate, (int, float)) and float(cand_rate) > 0:
                        actual_rate = round(float(cand_rate), 2)

                meta: dict[str, Any] = {
                    "ssh_host": ssh_host,
                    "ssh_port": ssh_port,
                    "ssh_user": ssh_user,
                    "cloud": tier,
                    "gpu_id": gpu_id,
                }
                if actual_rate is not None:
                    meta["cost_rate"] = actual_rate

                return SessionHandle(
                    provider=self.id,
                    session_id=pod_id,
                    gpu=gpu,
                    recipe_id=recipe_id,
                    remote_port=0,
                    local_port=0,
                    started_ms=int(time.time() * 1000),
                    log_path=str(log_path),
                    meta=meta,
                )
            except Exception as exc:
                # Partial-failure / cancellation safety: always terminate the created Pod so it never leaks billing.
                was_cancelled = bool(getattr(exc, "cancelled", False))
                err = (
                    DriverError(str(exc), capacity=False, cancelled=was_cancelled)
                    if not isinstance(exc, DriverError)
                    else DriverError(
                        str(exc),
                        capacity=False,
                        cancelled=was_cancelled,
                        http_status=getattr(exc, "http_status", None),
                    )
                )
                try:
                    self.stop(pod_id)
                except Exception:
                    err.uncertain_session_id = pod_id
                    err.capacity = False
                    raise err from exc

                if was_cancelled or (should_cancel and should_cancel()):
                    raise err from exc

                # Pod was confirmed terminated cleanly. Fall back to the next tier (e.g. COMMUNITY -> SECURE)
                # or let the allocator fall back to the next GPU target in the recipe.
                last_err = str(err)
                saw_host_failure = True
                _append_log(log_path, f"[{tier}] pod {pod_id} failed ({last_err}); terminated cleanly, falling back\n")
                continue

        if saw_capacity_failure or saw_host_failure:
            raise DriverError(
                last_err or f"RunPod {gpu} temporarily unavailable (no healthy host)",
                capacity=True,
            )
        raise DriverError(last_err or f"Failed to allocate RunPod {gpu}", capacity=False)

    def _session_ssh(self, session: SessionHandle) -> tuple[str, int, str]:
        host = str((session.meta or {}).get("ssh_host") or "").strip()
        port = (session.meta or {}).get("ssh_port")
        user = str((session.meta or {}).get("ssh_user") or "root").strip() or "root"
        if host and isinstance(port, int) and port > 0:
            return host, port, user
        pod = self._request("GET", f"/v2/pods/{urllib.parse.quote(session.session_id, safe='')}")
        found = self._extract_direct_ssh(pod) if isinstance(pod, dict) else None
        if not found:
            raise DriverError(f"RunPod pod {session.session_id} has no direct SSH endpoint")
        session.meta["ssh_host"], session.meta["ssh_port"], session.meta["ssh_user"] = found
        return found

    def bootstrap(
        self,
        session: SessionHandle,
        runtime: dict[str, Any],
        recipe: dict[str, Any],
        api_key: str,
        on_progress: ProgressCallback | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        bootstrap_script = str(runtime.get("bootstrap_script") or "").strip()
        if not bootstrap_script:
            raise DriverError(f"Runtime {runtime.get('id', '?')} has no bootstrap_script")

        remote_port = int(runtime.get("port", 18100))
        session.remote_port = remote_port
        key_path, _ = self.ensure_ssh_key()
        ssh_host, ssh_port, ssh_user = self._session_ssh(session)

        idle_stop_s = max(300, int(recipe.get("_idle_stop_minutes") or 15) * 60)
        env_vars = {
            "OMARCHY_CLOUD_WORK_DIR": "/workspace/omarchy-cloud",
            "OMARCHY_CLOUD_RECIPE": session.recipe_id,
            "OMARCHY_CLOUD_PORT": str(remote_port),
            "OMARCHY_CLOUD_API_KEY": api_key,
            "OMARCHY_CLOUD_IDLE_STOP_SECONDS": str(idle_stop_s),
            "OMARCHY_CLOUD_POD_ID": session.session_id,
            "OMARCHY_CLOUD_ARTIFACTS_JSON": json.dumps(recipe.get("artifacts", [])),
            "OMARCHY_CLOUD_SERVER_ARGS": shlex.join(
                [str(a) for a in (recipe.get("server", {}).get("args") or [])]
            ),
        }
        key_env = (runtime.get("inputs") or {}).get("key", {}).get("env")
        if key_env:
            env_vars[str(key_env)] = api_key

        remote_watchdog = r"""
# Configure sshd ClientAliveInterval so suspended laptops drop their dead TCP session within ~60s.
if [ -d /etc/ssh/sshd_config.d ] && command -v sshd >/dev/null 2>&1; then
  if printf 'ClientAliveInterval 15\nClientAliveCountMax 4\n' > /etc/ssh/sshd_config.d/99-omarchy.conf 2>/dev/null \
     && sshd -t >/dev/null 2>&1; then
    SSHD_MASTER="$(awk '$4 == 1 && $2 ~ /^\(sshd\)$/ {print $1}' /proc/[0-9]*/stat 2>/dev/null | head -n1 || true)"
    [ -z "$SSHD_MASTER" ] && SSHD_MASTER="$(pgrep -o -x sshd 2>/dev/null || true)"
    if [ -n "$SSHD_MASTER" ]; then
      kill -HUP "$SSHD_MASTER" 2>/dev/null || echo "[omarchy] Warning: failed to HUP sshd master ($SSHD_MASTER)" >&2
    fi
  else
    rm -f /etc/ssh/sshd_config.d/99-omarchy.conf 2>/dev/null || true
    echo "[omarchy] Warning: sshd ClientAliveInterval check failed; keeping default sshd config" >&2
  fi
fi

# Remote dead-man's-switch: if the client SSH tunnel disappears for longer than
# OMARCHY_CLOUD_IDLE_STOP_SECONDS (e.g. laptop suspended/crashed/offline),
# terminate this Pod using ONLY the Pod-scoped credentials injected by RunPod itself.
mkdir -p /workspace/omarchy-cloud
chmod 700 /workspace/omarchy-cloud
cat <<'OMARCHY_WD' > /workspace/omarchy-cloud/remote-watchdog.sh
#!/usr/bin/env bash
LIMIT="${1:-900}"
FALLBACK_POD_ID="${2:-}"
if [ -r /etc/rp_environment ]; then
  # shellcheck disable=SC1091
  source /etc/rp_environment >/dev/null 2>&1 || true
fi
if [ -z "${RUNPOD_POD_ID:-}" ] && [ -r /proc/1/environ ]; then
  RUNPOD_POD_ID="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | grep -m1 '^RUNPOD_POD_ID=' | cut -d= -f2- || true)"
fi
if [ -z "${RUNPOD_API_KEY:-}" ] && [ -r /proc/1/environ ]; then
  RUNPOD_API_KEY="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | grep -m1 '^RUNPOD_API_KEY=' | cut -d= -f2- || true)"
fi
POD_ID="${RUNPOD_POD_ID:-$FALLBACK_POD_ID}"
export RUNPOD_POD_ID="${POD_ID}"
[ -n "${RUNPOD_API_KEY:-}" ] && export RUNPOD_API_KEY

terminate_self() {
  [ -z "$POD_ID" ] && return 1
  if command -v runpodctl >/dev/null 2>&1; then
    runpodctl remove pod "$POD_ID" >/dev/null 2>&1 && return 0
    runpodctl pod delete "$POD_ID" >/dev/null 2>&1 && return 0
  fi
  if [ -n "${RUNPOD_API_KEY:-}" ] && command -v python3 >/dev/null 2>&1; then
    python3 - "$POD_ID" <<'PY' >/dev/null 2>&1 && return 0
import os, sys, urllib.parse, urllib.request
pod_id = sys.argv[1]
token = os.environ.get("RUNPOD_API_KEY", "").strip()
if not token:
    sys.exit(1)
url = f"https://api.runpod.io/v2/pods/{urllib.parse.quote(pod_id, safe='')}"
req = urllib.request.Request(url, method="DELETE", headers={"Authorization": f"Bearer {token}"})
with urllib.request.urlopen(req, timeout=15) as resp:
    sys.exit(0 if 200 <= resp.status < 300 else 1)
PY
  fi
  if command -v runpodctl >/dev/null 2>&1; then
    runpodctl stop pod "$POD_ID" >/dev/null 2>&1 && return 0
  fi
  return 1
}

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
      echo "[$(date -Is)] remote-watchdog: no live SSH traffic for ${ABSENT}s (limit=${LIMIT}s); terminating pod ${POD_ID}" >&2
      if terminate_self; then
        exit 0
      fi
    fi
  fi
done
OMARCHY_WD
chmod 700 /workspace/omarchy-cloud/remote-watchdog.sh
pkill -f '/workspace/omarchy-cloud/remote-watchdog.sh' 2>/dev/null || true
nohup /workspace/omarchy-cloud/remote-watchdog.sh "${OMARCHY_CLOUD_IDLE_STOP_SECONDS}" "${OMARCHY_CLOUD_POD_ID}" >> /workspace/omarchy-cloud/remote-watchdog.log 2>&1 < /dev/null &
"""

        exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env_vars.items())
        full_script = f"#!/usr/bin/env bash\nset -euo pipefail\n{exports}\n{remote_watchdog}\n{bootstrap_script}\n"

        if on_progress:
            on_progress("downloading", 0.25, "Bootstrapping runtime and downloading weights")

        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = Path(session.log_path or (self.log_dir / f"{session.recipe_id}.log"))
        ssh_cmd = self._ssh_base_args(key_path, ssh_host, ssh_port, ssh_user) + ["bash"]

        retry_delays = self.bootstrap_retry_delays
        rc = 1
        for attempt in range(len(retry_delays) + 1):
            if should_cancel and should_cancel():
                raise DriverError("Bootstrap cancelled.", cancelled=True)
            with log_file.open("a", encoding="utf-8") as lf:
                lf.write(f"\n--- RunPod bootstrap attempt {attempt + 1}/{len(retry_delays) + 1} at {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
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
                    raise DriverError("Bootstrap timed out on RunPod — click for logs") from exc
            if rc == 0 or rc == 42:
                break
            if rc == 255 and attempt < len(retry_delays):
                sleep_left = float(retry_delays[attempt])
                while sleep_left > 0:
                    if should_cancel and should_cancel():
                        raise DriverError("Bootstrap cancelled.", cancelled=True)
                    step = min(0.5, sleep_left)
                    time.sleep(step)
                    sleep_left -= step
                continue
            break

        if rc != 0:
            raise DriverError(f"Bootstrap failed on RunPod (exit {rc}) — click for logs")

        if on_progress:
            on_progress("starting", 0.9, "Opening local SSH tunnel")

    def open_tunnel(
        self,
        session: SessionHandle,
        remote_port: int,
        local_port: int,
    ) -> TunnelHandle:
        key_path, _ = self.ensure_ssh_key()
        ssh_host, ssh_port, ssh_user = self._session_ssh(session)
        cmd = [
            "ssh",
            "-F",
            "/dev/null",
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self._known_hosts_path()}",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-i",
            str(key_path),
            "-L",
            f"127.0.0.1:{int(local_port)}:127.0.0.1:{int(remote_port)}",
            "-p",
            str(int(ssh_port)),
            f"{ssh_user}@{ssh_host}",
        ]
        log_file = Path(session.log_path or (self.log_dir / f"{session.recipe_id}.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise DriverError(f"RunPod SSH tunnel exited early (code {proc.returncode})")
            try:
                with socket.create_connection(("127.0.0.1", local_port), timeout=1.0):
                    return TunnelHandle(local_port=local_port, remote_port=remote_port, pid=proc.pid)
            except OSError:
                time.sleep(0.25)

        try:
            proc.terminate()
        except OSError:
            pass
        raise DriverError(f"Timed out opening RunPod SSH tunnel on 127.0.0.1:{local_port}")

    def status(self, session_id: str) -> str:
        if not session_id:
            return "inactive"
        if session_id.startswith("name:"):
            pod_name = session_id[5:].strip()
            if not pod_name:
                return "inactive"
            try:
                matches = self._find_pods_by_name(pod_name)
            except DriverError:
                return "failed"
            return self.status(matches[0]) if matches else "inactive"
        try:
            pod = self._request("GET", f"/v2/pods/{urllib.parse.quote(session_id, safe='')}")
        except DriverError:
            return "failed"
        if not isinstance(pod, dict):
            return "inactive"
        state = str(pod.get("status") or "").upper()
        if state == "RUNNING":
            return "active"
        if state in ("PROVISIONING", "STARTING"):
            return "activating"
        if state == "ERROR":
            return "failed"
        return "inactive"

    def stop(self, session_id: str) -> None:
        if not session_id:
            return
        if session_id.startswith("name:"):
            pod_name = session_id[5:].strip()
            if not pod_name:
                return
            matches = self._find_pods_by_name(pod_name)
            if matches:
                for pid in matches:
                    self.stop(pid)
                return
            # Never treat an empty name lookup as proof that no pod was created;
            # retain the pending record until provider termination is confirmed or
            # the user explicitly resolves it with `stop <recipe> --confirm-clear`.
            err = DriverError(
                f"No RunPod pod named {pod_name} found to confirm termination — verify in the RunPod dashboard, then run `stop <recipe> --confirm-clear` to resolve.",
                capacity=False,
            )
            setattr(err, "uncertain_not_found", True)
            raise err
        try:
            self._request("DELETE", f"/v2/pods/{urllib.parse.quote(session_id, safe='')}")
        except DriverError as exc:
            # HTTP 404 confirms the Pod is already terminated/deleted.
            if getattr(exc, "http_status", None) == 404:
                return
            raise

    def logs(self, session_id: str, lines: int = 100) -> str:
        if not session_id:
            return ""
        try:
            data = self._request("GET", f"/v2/pods/{urllib.parse.quote(session_id, safe='')}/logs")
            if isinstance(data, dict):
                return str(data.get("logs") or data)
            return str(data)
        except DriverError as exc:
            return f"Unable to fetch RunPod logs: {exc}"
