"""Atomic JSON state persistence, agent-local status.json bridge, and pi/opencode overlays."""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import shlex
import tempfile
import time
from pathlib import Path
from typing import Any, Callable


def _state_root() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "omarchy"


def _config_root() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "omarchy"


def _cache_root() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "omarchy"


def cloud_cache_dir() -> Path:
    return _cache_root() / "cloud-models"


def save_provider_gpu_cache(provider: str, gpus: list[dict[str, Any]]) -> Path:
    """Persist a provider's latest live GPU catalog (pricing + stock) atomically."""
    pid = str(provider or "").strip().lower()
    path = cloud_cache_dir() / "gpus" / f"{pid}.json"
    payload = {
        "schema": 1,
        "provider": pid,
        "fetched_ms": int(time.time() * 1000),
        "gpus": gpus,
    }
    write_atomic(path, json.dumps(payload, indent=2) + "\n")
    return path


def load_provider_gpu_cache(provider: str, max_age_s: float = 1800.0) -> dict[str, dict[str, Any]]:
    """Return a lookup map (lowercased gpu display_name/id -> live pricing & availability)."""
    pid = str(provider or "").strip().lower()
    if not pid:
        return {}
    path = cloud_cache_dir() / "gpus" / f"{pid}.json"
    data = read_json(path, default={})
    if not isinstance(data, dict):
        return {}
    fetched_ms = data.get("fetched_ms")
    if max_age_s > 0 and isinstance(fetched_ms, (int, float)):
        age_s = (time.time() * 1000 - float(fetched_ms)) / 1000.0
        if age_s > max_age_s:
            return {}
    raw_gpus = data.get("gpus")
    if not isinstance(raw_gpus, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for g in raw_gpus:
        if not isinstance(g, dict):
            continue
        com_p = g.get("community_price")
        sec_p = g.get("secure_price")
        com_ok = bool(g.get("community_cloud")) and isinstance(com_p, (int, float)) and float(com_p) > 0
        sec_ok = bool(g.get("secure_cloud")) and isinstance(sec_p, (int, float)) and float(sec_p) > 0
        # Prefer Secure Cloud pricing (primary pool); fall back to Community only for Community-only GPUs.
        if sec_ok:
            best_price: float | None = float(sec_p)
        elif com_ok:
            best_price = float(com_p)
        else:
            best_price = None
        stock = str(g.get("stock_status") or "").strip().upper()
        available = stock != "NONE"
        entry = {
            "id": str(g.get("id") or ""),
            "display_name": str(g.get("display_name") or g.get("id") or ""),
            "cost_rate": round(best_price, 2) if best_price is not None else None,
            "secure_cloud": bool(g.get("secure_cloud")),
            "community_cloud": bool(g.get("community_cloud")),
            "community_price": round(float(com_p), 2) if isinstance(com_p, (int, float)) and float(com_p) > 0 else None,
            "secure_price": round(float(sec_p), 2) if isinstance(sec_p, (int, float)) and float(sec_p) > 0 else None,
            "available": available,
            "stock_status": stock,
        }
        for key in (entry["display_name"].lower(), entry["id"].lower()):
            if key:
                out[key] = entry
    return out


def cloud_state_dir() -> Path:
    return _state_root() / "cloud-models"


def local_state_dir() -> Path:
    return _state_root() / "agent-local"


def local_config_dir() -> Path:
    return _config_root() / "agent-local"


def cloud_config_dir() -> Path:
    return _config_root() / "cloud-models"


def write_atomic(path: Path, text: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        if mode is not None:
            os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {} if default is None else default


def ensure_api_key() -> tuple[Path, str]:
    """Reuse (or create) omarchy-local-ai's shared local key so Fantasi & Flowtunes auth seamlessly."""
    local_key = local_config_dir() / "key"
    if local_key.is_file():
        value = local_key.read_text(encoding="utf-8").strip()
        if value:
            return local_key, value

    token = secrets.token_hex(24)
    local_key.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(local_key, token + "\n", mode=0o600)
    return local_key, token


def load_cloud_status() -> dict[str, Any]:
    data = read_json(cloud_state_dir() / "status.json", default={})
    if not isinstance(data, dict):
        data = {}
    data.setdefault("schema", 1)
    data.setdefault("models", {})
    data.setdefault("providers", {})
    data.setdefault("last", None)
    return data


def save_cloud_status(record: dict[str, Any], sync_bridge: bool = True) -> dict[str, Any]:
    sdir = cloud_state_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    with (sdir / "status.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record["updated_ms"] = int(time.time() * 1000)
        write_atomic(sdir / "status.json", json.dumps(record, indent=2) + "\n")
        if sync_bridge:
            sync_agent_local_bridge(record)
    return record


class NoOpMutation(Exception):
    """Raised inside a mutate_cloud_status callback when no write should be committed."""


def mutate_cloud_status(
    mutator: Callable[[dict[str, Any]], Any],
    sync_bridge: bool = True,
) -> tuple[dict[str, Any], Any]:
    """Run an atomic read-modify-write on status.json under an exclusive flock."""
    sdir = cloud_state_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    with (sdir / "status.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = load_cloud_status()
        try:
            result = mutator(record)
        except NoOpMutation:
            return record, None
        record["updated_ms"] = int(time.time() * 1000)
        write_atomic(sdir / "status.json", json.dumps(record, indent=2) + "\n")
        if sync_bridge:
            sync_agent_local_bridge(record)
    return record, result


def save_cloud_list(entries: list[dict[str, Any]]) -> None:
    sdir = cloud_state_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    write_atomic(sdir / "list.json", json.dumps(entries, indent=2) + "\n")


def load_cloud_usage() -> dict[str, Any]:
    data = read_json(cloud_state_dir() / "usage.json", default={})
    return data if isinstance(data, dict) else {}


def save_cloud_usage(usage_map: dict[str, Any]) -> None:
    sdir = cloud_state_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    with (sdir / "usage.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_atomic(sdir / "usage.json", json.dumps(usage_map, indent=2) + "\n")


def update_cloud_usage(updates: dict[str, Any]) -> dict[str, Any]:
    """Merge per-provider usage snapshots into usage.json under an exclusive flock."""
    sdir = cloud_state_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    with (sdir / "usage.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = load_cloud_usage()
        merged = dict(current)
        for pid, entry in updates.items():
            merged[str(pid)] = entry
        write_atomic(sdir / "usage.json", json.dumps(merged, indent=2) + "\n")
    return merged


def _to_agent_local_model_record(rid: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Convert a cloud model entry into the exact model_record shape Fantasi & Flowtunes read."""
    port = int(entry.get("port") or 18100)
    kind = str(entry.get("kind") or "text")
    endpoint = f"http://127.0.0.1:{port}/v1"
    rec: dict[str, Any] = {
        "error": str(entry.get("error") or ""),
        "fits": True,
        "fit_reason": "",
        "shared": False,
        "cloud": True,
        "cloud_provider": str(entry.get("provider") or ""),
        "recipe": rid,
        "kind": kind,
        "edit": bool(entry.get("edit", False)),
        "name": str(entry.get("name") or rid),
        "vendor": str(entry.get("vendor") or ""),
        "runtime": str(entry.get("runtime") or ""),
        "image": "",
        "ctx": entry.get("ctx"),
        "unit": str(entry.get("unit") or "inactive"),
        "sub_state": "running" if entry.get("unit") == "active" else "dead",
        "result": "success" if not entry.get("error") else "exit-code",
        "port": port,
        "endpoint": endpoint,
        "observed": entry.get("observed"),
        "ram_total_gib": entry.get("memory_gib") or 96,
        "since_ms": entry.get("since_ms"),
        "expected_load_seconds": entry.get("expected_load_seconds") or 600,
        "expected_stop_seconds": entry.get("expected_stop_seconds") or 10,
        "expected_remove_seconds": None,
    }
    if kind == "music":
        rec["vocals"] = bool(entry.get("vocals", True))
    if kind == "video" and entry.get("max_seconds"):
        rec["max_seconds"] = int(entry["max_seconds"])
    return rec


def sync_agent_local_bridge(cloud_status: dict[str, Any]) -> None:
    """Safely merge active cloud image/video/music models into agent-local/status.json.

    Preserves every non-cloud entry owned by omarchy-local-ai under status.lock so
    Fantasi and Flowtunes discover running cloud models without recompilation.
    """
    ldir = local_state_dir()
    ldir.mkdir(parents=True, exist_ok=True)
    status_path = ldir / "status.json"
    with (ldir / "status.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        local_data = read_json(status_path, default={})
        if not isinstance(local_data, dict):
            local_data = {}
        models = local_data.get("models")
        if not isinstance(models, dict):
            models = {}

        # Remove stale cloud-bridged entries first, keep every real local model intact.
        preserved = {k: v for k, v in models.items() if not (isinstance(v, dict) and v.get("cloud") is True)}

        cloud_models = cloud_status.get("models") or {}
        for rid, entry in cloud_models.items():
            if not isinstance(entry, dict):
                continue
            kind = str(entry.get("kind") or "text")
            unit = str(entry.get("unit") or "inactive")
            # Bridge image/video/music models while active/activating so Fantasi & Flowtunes see them.
            if kind in ("image", "video", "music") and unit in ("active", "activating"):
                preserved[rid] = _to_agent_local_model_record(rid, entry)

        local_data["models"] = preserved
        local_data.setdefault("share_error", "")
        local_data.setdefault("last", None)
        local_data.setdefault("link", {"state": "none"})
        write_atomic(status_path, json.dumps(local_data, indent=2) + "\n")


def _pi_extension_source(targets: list[dict[str, Any]]) -> str:
    providers: dict[str, dict[str, Any]] = {}
    for t in targets:
        providers.setdefault(
            t["provider"],
            {
                "name": t["provider_name"],
                "apiKey": "!cat -- " + shlex.quote(t["key_path"]),
                "api": "openai-completions",
                "models": [],
            },
        )["models"].append(
            {
                "type": "chat",
                "id": t["model"],
                "name": t["name"],
                "baseUrl": t["base_url"],
                "reasoning": bool(t.get("reasoning", False)),
                "input": t["input"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": t["ctx"],
                "maxTokens": t["max_tokens"],
            }
        )
    registrations = "".join(
        f"  pi.registerProvider({json.dumps(name)}, {json.dumps(provider, indent=2)});\n"
        for name, provider in providers.items()
    )
    return f"// Generated by omarchy-cloud-ai for active cloud GPU models.\nexport default function (pi) {{\n{registrations}}}\n"


def _cloud_text_targets(cloud_status: dict[str, Any]) -> list[dict[str, Any]]:
    key_file, _ = ensure_api_key()
    targets: list[dict[str, Any]] = []
    for rid, entry in (cloud_status.get("models") or {}).items():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("kind") or "text") != "text":
            continue
        if str(entry.get("unit") or "") != "active":
            continue
        provider = str(entry.get("provider") or "cloud")
        port = int(entry.get("port") or 18100)
        targets.append(
            {
                "recipe": rid,
                "provider": f"omarchy-cloud-{provider}",
                "provider_name": f"Omarchy Cloud ({provider})",
                "model": rid,
                "name": str(entry.get("name") or rid),
                "base_url": str(entry.get("endpoint") or f"http://127.0.0.1:{port}/v1"),
                "key_path": str(key_file),
                "ctx": int(entry.get("ctx") or 131072),
                "max_tokens": int(entry.get("max_tokens") or 16384),
                "reasoning": bool(entry.get("reasoning", False)),
                "input": list(entry.get("input") or ["text"]),
            }
        )
    return targets


def write_pi_overlay(recipe_id: str, cloud_status: dict[str, Any]) -> tuple[str, str, str]:
    targets = _cloud_text_targets(cloud_status)
    match = next((t for t in targets if t["recipe"] == recipe_id), None)
    if not match:
        raise ValueError(f"Cloud text model '{recipe_id}' is not active")
    overlays_dir = cloud_config_dir() / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    path = overlays_dir / f"pi-{recipe_id}.ts"
    write_atomic(path, _pi_extension_source([match]))
    return str(path), match["provider"], match["model"]


def write_opencode_overlay(recipe_id: str, cloud_status: dict[str, Any]) -> tuple[str, str, str]:
    targets = _cloud_text_targets(cloud_status)
    match = next((t for t in targets if t["recipe"] == recipe_id), None)
    if not match:
        raise ValueError(f"Cloud text model '{recipe_id}' is not active")
    overlay = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            match["provider"]: {
                "npm": "@ai-sdk/openai-compatible",
                "name": match["provider_name"],
                "options": {
                    "baseURL": match["base_url"],
                    "apiKey": "{file:" + match["key_path"] + "}",
                },
                "models": {
                    match["model"]: {
                        "name": match["name"],
                        "limit": {"context": match["ctx"], "output": match["max_tokens"]},
                        "attachment": "image" in match["input"],
                        "modalities": {"input": match["input"], "output": ["text"]},
                    }
                },
            }
        },
    }
    overlays_dir = cloud_config_dir() / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    path = overlays_dir / f"opencode-{recipe_id}.json"
    write_atomic(path, json.dumps(overlay, indent=2) + "\n")
    return str(path), match["provider"], match["model"]
