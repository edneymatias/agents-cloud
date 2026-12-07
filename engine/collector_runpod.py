#!/usr/bin/python3
"""Collect RunPod USD balance and cloud LLM token stats into an Omarchy usage record."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
PLUGIN_DIR = ENGINE_DIR.parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

sys.dont_write_bytecode = True
from collectors import (  # noqa: E402
    LimitsCache,
    Stats,
    base_record,
    now_ms,
    opencode_db,
    pi_session_roots,
    scan_opencode,
    scan_pi_sessions,
)
from engine.providers import get_driver  # noqa: E402
from engine.state import save_provider_gpu_cache, write_atomic  # noqa: E402

AGENT_ID = "runpod"
AGENT_NAME = "RunPod"
PROVIDER_ID = "omarchy-cloud-runpod"
AUTH_HELP = "Sign in to RunPod with your API key."


def _usage_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "omarchy" / "agents" / "usage"


def _cache_path() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "omarchy" / "agents" / "runpod-balance.json"


def _balance_record(remaining: float | None, currency: str = "USD") -> dict[str, Any] | None:
    if remaining is None:
        return None
    return {
        "remaining": round(float(remaining), 2),
        "currency": currency,
    }


def collect_record(force: bool = False, driver: Any = None) -> dict[str, Any]:
    drv = driver or get_driver("runpod")
    cpath = _cache_path()
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cache = LimitsCache.at(cpath)
    kept = cache.data.get("balance") if isinstance(cache.data, dict) else None
    fetched_at = cache.fetched_at

    balance_obj: dict[str, Any] | None = None
    stale = False
    status_text = ""
    auth_help = ""
    tier_label = ""
    authenticated = False

    is_authed_fn = getattr(drv, "is_authenticated", None)
    has_local_key = bool(is_authed_fn()) if callable(is_authed_fn) else True

    if not has_local_key:
        authenticated = False
        balance_obj = None
        status_text = "Not signed in to RunPod"
        auth_help = AUTH_HELP
        try:
            cpath.unlink(missing_ok=True)
        except OSError:
            pass
    elif kept and cache.fresh(force, allow_empty=True):
        authenticated = True
        balance_obj = _balance_record(kept.get("remaining"), str(kept.get("currency") or "USD"))
        tier_label = str(kept.get("tierLabel") or "")
    else:
        snap = drv.usage()
        if snap.authenticated and not snap.error:
            authenticated = True
            if snap.burn_rate_per_hour and snap.burn_rate_per_hour > 0:
                tier_label = f"${snap.burn_rate_per_hour:.2f}/h"
            elif snap.active_sessions:
                tier_label = f"{len(snap.active_sessions)} active"
            balance_obj = _balance_record(snap.remaining, snap.unit or "USD")
            fetched_at = now_ms()
            if balance_obj is not None:
                cache.save([], balance={**balance_obj, "tierLabel": tier_label})
            # Refresh live GPU pricing & availability cache alongside balance polling.
            try:
                list_fn = getattr(drv, "list_gpus", None)
                if callable(list_fn):
                    gpus = list_fn()
                    if isinstance(gpus, list) and gpus:
                        save_provider_gpu_cache(AGENT_ID, gpus)
            except Exception:
                pass
        else:
            authenticated = snap.authenticated
            status_text = snap.error or "Unable to check RunPod balance"
            auth_help = AUTH_HELP if not snap.authenticated else ""
            if kept and snap.authenticated:
                stale = True
                balance_obj = _balance_record(kept.get("remaining"), str(kept.get("currency") or "USD"))
                tier_label = str(kept.get("tierLabel") or "")

    stats = Stats()
    try:
        scan_pi_sessions(
            stats,
            pi_session_roots(),
            accept=lambda prov, _model, _msg: str(prov or "").strip().lower() == PROVIDER_ID,
            pattern=r'"provider"\s*:\s*"omarchy-cloud-runpod"',
        )
    except Exception:
        pass
    try:
        db_path = opencode_db()
        if db_path and Path(db_path).is_file():
            scan_opencode(
                stats,
                db_path,
                accept=lambda prov, _model, _entry: str(prov or "").strip().lower() == PROVIDER_ID,
            )
    except Exception:
        pass

    snap_stats = stats.snapshot()
    has_stats = bool(snap_stats.get("modelUsage") or snap_stats.get("daily"))
    ready = bool(balance_obj is not None or has_stats or authenticated)

    record = base_record(
        AGENT_ID,
        AGENT_NAME,
        ready=ready,
        hasLocalStats=has_stats,
        tierLabel=tier_label,
        usageStatusText=status_text,
        authHelpText=auth_help,
        limitsStale=stale,
        limitsFetchedAt=fetched_at,
        **snap_stats,
    )
    if balance_obj is not None:
        record["balance"] = balance_obj
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect RunPod usage for Omarchy Agents panel")
    parser.add_argument("--force", action="store_true", help="Bypass the balance cache")
    parser.add_argument("--write", action="store_true", help="Write directly to ~/.local/state/omarchy/agents/usage/runpod.json")
    args = parser.parse_args(argv)

    record = collect_record(force=args.force)
    payload = json.dumps(record, indent=2) + "\n"
    if args.write:
        target = _usage_dir() / f"{AGENT_ID}.json"
        write_atomic(target, payload)
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
