#!/usr/bin/python3
"""Collect Google Colab Compute Units balance and cloud LLM token stats into an Omarchy usage record."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
PLUGIN_DIR = ENGINE_DIR.parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

# Use the plugin's bundled collectors.py (identical to Omarchy's shared plumbing).
sys.dont_write_bytecode = True
from collectors import (  # noqa: E402
    LimitsCache,
    Stats,
    base_record,
    now_ms,
    opencode_db,
    pi_session_roots,
    read_json,
    scan_opencode,
    scan_pi_sessions,
)
from engine.providers import get_driver  # noqa: E402
from engine.state import write_atomic  # noqa: E402

AGENT_ID = "colab"
AGENT_NAME = "Google Colab"
PROVIDER_ID = "omarchy-cloud-colab"
AUTH_HELP = "Sign in to Google Colab with google-colab-cli (`colab --auth=oauth2 usage`)."


def _usage_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "omarchy" / "agents" / "usage"


def _cache_path() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "omarchy" / "agents" / "colab-balance.json"


def _config_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "omarchy" / "agents" / "colab.json"


def _configured_funded_cu() -> float | None:
    cfg = read_json(_config_path())
    val = cfg.get("fundedCU") if isinstance(cfg, dict) else None
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    return None


def _balance_record(remaining: float | None, funded: float | None, currency: str = "CU") -> dict[str, Any] | None:
    if remaining is None:
        return None
    rec: dict[str, Any] = {
        "remaining": round(float(remaining), 2),
        "currency": currency,
    }
    if funded is not None and funded > 0:
        rec["funded"] = round(float(funded), 2)
    return rec


def collect_record(force: bool = False, driver: Any = None) -> dict[str, Any]:
    drv = driver or get_driver("colab")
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

    if kept and cache.fresh(force, allow_empty=True):
        authenticated = True
        balance_obj = _balance_record(kept.get("remaining"), kept.get("funded"), str(kept.get("currency") or "CU"))
        tier_label = str(kept.get("tierLabel") or "")
    else:
        snap = drv.usage()
        if snap.authenticated and not snap.error:
            authenticated = True
            funded = snap.total or _configured_funded_cu()
            if snap.burn_rate_per_hour:
                tier_label = f"{snap.burn_rate_per_hour:.2f} {snap.unit}/h"
            elif snap.active_sessions:
                tier_label = f"{len(snap.active_sessions)} active"
            balance_obj = _balance_record(snap.remaining, funded, snap.unit or "CU")
            fetched_at = now_ms()
            if balance_obj is not None:
                cache.save([], balance={**balance_obj, "tierLabel": tier_label})
        else:
            authenticated = snap.authenticated
            status_text = snap.error or "Unable to check Colab compute units"
            auth_help = AUTH_HELP if not snap.authenticated else ""
            if kept:
                stale = True
                balance_obj = _balance_record(kept.get("remaining"), kept.get("funded"), str(kept.get("currency") or "CU"))
                tier_label = str(kept.get("tierLabel") or "")

    # Local token stats from pi & opencode sessions routed to omarchy-cloud-colab.
    stats = Stats()
    try:
        scan_pi_sessions(
            stats,
            pi_session_roots(),
            accept=lambda prov, _model, _msg: str(prov or "").strip().lower() == PROVIDER_ID,
            pattern=r'"provider"\s*:\s*"omarchy-cloud-colab"',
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
    parser = argparse.ArgumentParser(description="Collect Google Colab usage for Omarchy Agents panel")
    parser.add_argument("--force", action="store_true", help="Bypass the 15s balance cache")
    parser.add_argument("--write", action="store_true", help="Write directly to ~/.local/state/omarchy/agents/usage/colab.json")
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
