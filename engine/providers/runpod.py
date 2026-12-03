"""RunPod cloud GPU driver using stdlib HTTPS against RunPod REST API v2 (zero external CLI)."""

from __future__ import annotations

import getpass
import json
import os
import stat
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .base import CloudDriver, DriverError, ProgressCallback, SessionHandle, TunnelHandle, UsageSnapshot

API_BASE_URL = "https://api.runpod.io"
DEFAULT_TIMEOUT_S = 20


def _config_dir() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "omarchy" / "cloud-models"


def key_file_path() -> Path:
    return _config_dir() / "runpod.key"


class RunPodDriver(CloudDriver):
    id = "runpod"
    display_name = "RunPod"
    cost_unit = "USD/h"

    def __init__(self, base_url: str = API_BASE_URL, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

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
            "User-Agent": "agents-cloud/0.2",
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
                            detail = str(err_json.get("message") or err_json.get("error") or err_raw)
                        else:
                            detail = err_raw
                    except json.JSONDecodeError:
                        detail = err_raw
            except Exception:
                pass
            if exc.code == 401:
                raise DriverError("RunPod API key rejected (unauthorized).") from exc
            if exc.code == 403:
                raise DriverError(f"RunPod API key missing permission: {detail or 'forbidden'}") from exc
            raise DriverError(f"RunPod API HTTP {exc.code}: {detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise DriverError(f"Unable to reach RunPod API: {exc.reason}") from exc
        except OSError as exc:
            raise DriverError(f"RunPod API network error: {exc}") from exc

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
        # Validate against REST API v2 account or balance endpoint.
        account = self._request("GET", "/v2/account", api_key=key)
        if not isinstance(account, dict) or not account.get("id"):
            raise DriverError("RunPod API key did not return a valid account.")
        self._save_api_key(key)

    def logout(self) -> None:
        try:
            key_file_path().unlink(missing_ok=True)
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
                            "gpu": str(gpu_cfg.get("type") or gpu_cfg.get("displayName") or ""),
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

    def list_gpus(self) -> list[dict[str, Any]]:
        """Query live RunPod GPU catalog, pricing, and pod availability via REST API v2."""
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
        return out

    def check_availability(self, gpu: str) -> bool | None:
        target = str(gpu or "").strip().lower()
        if not target:
            return None
        try:
            gpus = self.list_gpus()
        except DriverError:
            return None
        for g in gpus:
            if target in (g["id"].lower(), g["display_name"].lower()):
                stock = g["stock_status"].strip().upper()
                if not stock or stock == "NONE":
                    return False
                return True
        return False

    def provision(
        self,
        gpu: str,
        recipe_id: str,
        on_progress: ProgressCallback | None = None,
    ) -> SessionHandle:
        raise DriverError("RunPod pod provisioning is coming in the next step after GPU pricing discovery.")

    def bootstrap(
        self,
        session: SessionHandle,
        runtime: dict[str, Any],
        recipe: dict[str, Any],
        api_key: str,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        raise DriverError("RunPod pod bootstrap is coming in the next step.")

    def open_tunnel(
        self,
        session: SessionHandle,
        remote_port: int,
        local_port: int,
    ) -> TunnelHandle:
        raise DriverError("RunPod SSH tunnel is coming in the next step.")

    def status(self, session_id: str) -> str:
        if not session_id:
            return "inactive"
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
        self._request("DELETE", f"/v2/pods/{urllib.parse.quote(session_id, safe='')}")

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
