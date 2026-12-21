#!/usr/bin/python3
"""CLI engine for omarchy-cloud-ai: decoupled cloud GPU recipes for Omarchy."""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Allow running both as `python3 engine/cloud_ai.py` and imported as `engine.cloud_ai`.
ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR.parent))

from engine.catalog import CloudCatalog, load_catalog  # noqa: E402
from engine.providers import DRIVERS, DriverError, get_driver  # noqa: E402
from engine.state import (  # noqa: E402
    NoOpMutation,
    cloud_state_dir,
    ensure_api_key,
    load_cloud_status,
    load_provider_gpu_cache,
    local_state_dir,
    mutate_cloud_status,
    save_cloud_list,
    save_cloud_usage,
    save_provider_gpu_cache,
    sync_agent_local_bridge,
    update_cloud_usage,
    write_opencode_overlay,
    write_pi_overlay,
)
from engine.watchdog import IdleWatchdogProxy  # noqa: E402


DEFAULT_WAIT_FOR_GPU_SECONDS = 30 * 60
WAIT_POLL_BASE_SECONDS = 60
WAIT_POLL_MAX_SECONDS = 90


def _is_capacity_error(err: Exception | str) -> bool:
    if getattr(err, "uncertain_session_id", None):
        return False
    return bool(getattr(err, "capacity", False))


class _AllocationCancelled(RuntimeError):
    """Raised when cancellation is observed before a provider session is allocated."""


class _SessionCancelled(RuntimeError):
    """Raised when cancellation is observed after a provider session was allocated."""


def _allocate_with_wait(
    targets: list[dict[str, Any]],
    rid: str,
    on_target_switch: Callable[[dict[str, Any], int, int], None],
    on_progress: Callable[[str, float | None, str], None],
    *,
    wait_seconds: int = DEFAULT_WAIT_FOR_GPU_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    jitter_fn: Callable[[], int] = lambda: random.randint(-5, 5),
    driver_getter: Callable[[str], Any] = get_driver,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[Any, Any, str, str]:
    """Allocate a cloud GPU across fallback targets, politely waiting for capacity.

    Providers that implement `check_availability(gpu)` are probed without allocating
    VMs; providers returning `None` (such as Google Colab) probe directly via
    `provision()`. Non-capacity errors (auth expired, session limits) fail fast.
    """
    deadline = clock_fn() + max(0, wait_seconds)
    last_prov_err: Exception | None = None
    round_idx = 0

    while True:
        if should_cancel and should_cancel():
            raise _AllocationCancelled("Allocation cancelled before provisioning.")
        saw_capacity_block = False
        has_tiered_targets = any(
            getattr(driver_getter(str(t["provider"])), "supports_cloud_tiers", False)
            for t in targets
        )
        if has_tiered_targets:
            secure_pool = list(targets)
            community_pool = sorted(
                targets,
                key=lambda t: (
                    0 if t.get("available", True) else 1,
                    float(t["community_price"])
                    if isinstance(t.get("community_price"), (int, float)) and float(t["community_price"]) > 0
                    else (
                        float(t["cost_rate"])
                        if isinstance(t.get("cost_rate"), (int, float)) and float(t["cost_rate"]) > 0
                        else 999999.0
                    ),
                ),
            )
            pools: list[tuple[tuple[str, ...] | None, list[dict[str, Any]]]] = [
                (("SECURE",), secure_pool),
                (("COMMUNITY",), community_pool),
            ]
        else:
            pools = [(None, targets)]

        attempt_idx = 0
        probed_this_round: set[str] = set()
        for pool_tiers, pool_targets in pools:
            for cand in pool_targets:
                if should_cancel and should_cancel():
                    raise _AllocationCancelled("Allocation cancelled before provisioning.")
                cand_provider = str(cand["provider"])
                cand_gpu = str(cand["gpu"])
                cand_driver = driver_getter(cand_provider)
                driver_tiered = bool(getattr(cand_driver, "supports_cloud_tiers", False))
                eff_tiers = pool_tiers if driver_tiered else None
                if pool_tiers is not None and not driver_tiered and pool_tiers != ("SECURE",):
                    continue
                if round_idx > 0 or attempt_idx > 0:
                    on_target_switch(cand, round_idx, attempt_idx)
                attempt_idx += 1

                if eff_tiers is not None:
                    reuse_cache = cand_provider in probed_this_round
                    probed_this_round.add(cand_provider)
                    avail = cand_driver.check_availability(
                        cand_gpu, allowed_tiers=eff_tiers, use_cache=reuse_cache
                    )
                else:
                    avail = cand_driver.check_availability(cand_gpu)
                if avail is False:
                    saw_capacity_block = True
                    continue

                if should_cancel and should_cancel():
                    raise _AllocationCancelled("Allocation cancelled before provisioning.")

                try:
                    if eff_tiers is not None:
                        session = cand_driver.provision(
                            gpu=cand_gpu,
                            recipe_id=rid,
                            on_progress=on_progress,
                            should_cancel=should_cancel,
                            allowed_tiers=eff_tiers,
                        )
                    else:
                        session = cand_driver.provision(
                            gpu=cand_gpu,
                            recipe_id=rid,
                            on_progress=on_progress,
                            should_cancel=should_cancel,
                        )
                    return session, cand_driver, cand_provider, cand_gpu
                except Exception as prov_exc:
                    last_prov_err = prov_exc
                    if getattr(prov_exc, "cancelled", False) and not getattr(prov_exc, "uncertain_session_id", None):
                        raise _AllocationCancelled("Allocation cancelled during provisioning.") from prov_exc
                    if _is_capacity_error(prov_exc):
                        saw_capacity_block = True
                        continue
                    raise

        remaining = deadline - clock_fn()
        if not saw_capacity_block or remaining <= 0:
            raise last_prov_err or DriverError(f"No GPU available for {rid}")

        base_wait = min(WAIT_POLL_BASE_SECONDS + round_idx * 10, WAIT_POLL_MAX_SECONDS)
        wait_s = max(1, min(int(remaining), base_wait + jitter_fn()))
        mins_left = max(1, int((remaining + 59) // 60))
        on_progress(
            "allocating",
            0.05,
            f"Waiting for GPU — retrying in {wait_s}s ({mins_left}m left)",
        )
        if should_cancel and sleep_fn is time.sleep:
            slept = 0.0
            while slept < wait_s:
                if should_cancel():
                    raise _AllocationCancelled("Allocation cancelled while waiting for GPU.")
                step = min(1.0, wait_s - slept)
                sleep_fn(step)
                slept += step
        else:
            sleep_fn(wait_s)
        round_idx += 1


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _provider_icon_path(provider_id: str) -> str | None:
    if not provider_id:
        return None
    svg = ENGINE_DIR.parent / "assets" / f"{provider_id.lower()}.svg"
    return str(svg) if svg.is_file() else None


def _notify(
    title: str,
    body: str,
    urgency: str = "normal",
    glyph: str = "󰅟",
    exec_cmd: list[str] | None = None,
    sticky: bool = False,
    image: str | None = None,
) -> None:
    if os.environ.get("OMARCHY_NO_NOTIFY") == "1":
        return
    binary = "/usr/share/omarchy/bin/omarchy-notification-send"
    if not Path(binary).is_file():
        binary = "omarchy-notification-send"
    cmd = [binary, "-u", urgency]
    if image and Path(image).is_file():
        cmd += ["--image", image]
    else:
        cmd += ["-g", glyph]
    if sticky:
        cmd.append("--sticky")
    cmd += [title, body]
    if exec_cmd:
        cmd += ["--exec", *exec_cmd]
    try:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        pass


def _probe_providers() -> tuple[dict[str, tuple[bool, str]], dict[str, list[str]]]:
    auth_result: dict[str, tuple[bool, str]] = {}
    eligible_result: dict[str, list[str]] = {}
    usage_out: dict[str, Any] = {}
    for pid in DRIVERS:
        driver = get_driver(pid)
        avail, reason = driver.is_available()
        if not avail:
            auth_result[pid] = (False, reason)
            usage_out[pid] = {
                "provider": pid,
                "authenticated": False,
                "remaining": None,
                "total": None,
                "burn_rate_per_hour": None,
                "unit": getattr(driver, "cost_unit", "CU").split("/")[0],
                "eligible_gpus": [],
                "active_sessions": [],
                "error": reason,
                "fetched_ms": int(time.time() * 1000),
            }
            continue
        snap = driver.usage()
        usage_out[pid] = {
            "provider": snap.provider,
            "authenticated": snap.authenticated,
            "remaining": snap.remaining,
            "total": snap.total,
            "burn_rate_per_hour": snap.burn_rate_per_hour,
            "unit": snap.unit,
            "eligible_gpus": snap.eligible_gpus,
            "active_sessions": snap.active_sessions,
            "error": snap.error,
            "fetched_ms": int(time.time() * 1000),
        }
        if snap.eligible_gpus:
            eligible_result[pid] = list(snap.eligible_gpus)
        if not snap.authenticated:
            auth_result[pid] = (False, f"Sign in to {driver.display_name} first")
        elif snap.remaining is not None and snap.remaining <= 0:
            auth_result[pid] = (False, f"No {snap.unit} balance available on {driver.display_name}")
        else:
            auth_result[pid] = (True, "")
    update_cloud_usage(usage_out)
    return auth_result, eligible_result


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _proc_starttime(pid: Any) -> int | None:
    """Return Linux /proc/<pid>/stat field 22 (starttime in clock ticks) to guard against PID reuse."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen < 0:
            return None
        fields = stat_text[rparen + 2 :].split()
        # Field 3 is index 0 after ')'; field 22 (starttime) is index 19.
        if len(fields) > 19:
            return int(fields[19])
    except (OSError, ValueError):
        return None
    return None


def _proc_cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]


def _pid_matches(
    pid: Any,
    expected_start: Any = None,
    expected_role: str | None = None,
    *,
    rid: str | None = None,
    session_id: str | None = None,
    internal_port: Any = None,
) -> bool:
    """Verify pid is alive, has matching Linux starttime ticks, and matches our exact worker cmdline.

    Legacy worker records without `expected_start` ticks are never considered verified and will
    not be signaled (preventing PID-reuse signals to unrelated processes such as user SSH sessions).
    """
    if not isinstance(expected_start, int) or expected_start <= 0:
        return False
    if not _pid_alive(pid):
        return False
    actual_start = _proc_starttime(pid)
    if actual_start is None or actual_start != expected_start:
        return False
    if expected_role:
        cmdline = _proc_cmdline(pid)
        if not cmdline:
            return False
        joined = " ".join(cmdline)
        if expected_role == "runner":
            if "cloud_ai.py" not in joined or not any(tok in cmdline for tok in ("use", "start")):
                return False
            if rid and rid not in cmdline:
                return False
        elif expected_role == "watchdog":
            if "cloud_ai.py" not in joined or "_watchdog" not in cmdline:
                return False
            if rid and rid not in cmdline:
                return False
        elif expected_role == "stopper":
            if "cloud_ai.py" not in joined or not any(
                tok in cmdline for tok in ("stop", "remove", "use", "start", "_watchdog")
            ):
                return False
        elif expected_role == "tunnel":
            # Require our exact tunnel fingerprint (session id, dedicated SSH key path, or bound port).
            has_session = bool(session_id) and str(session_id) in joined
            has_port = isinstance(internal_port, int) and internal_port > 0 and f"127.0.0.1:{internal_port}:" in joined
            has_key = "omarchy/cloud-models/id_ed25519" in joined
            if not (has_session or has_port or has_key):
                return False
    return True


def _terminate_worker(entry: dict[str, Any], pid_key: str, role: str, rid: str | None = None) -> None:
    pid = entry.get(pid_key)
    if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        return
    if not _pid_matches(
        pid,
        entry.get(f"{pid_key}_start"),
        role,
        rid=rid or entry.get("recipe"),
        session_id=entry.get("session_id"),
        internal_port=entry.get("internal_port"),
    ):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def _reconcile_stale_pids(_status: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reconcile dead local workers per-recipe under status.lock without overwriting unrelated entries.

    Reads fresh state, runs slow provider cleanup outside the lock, then merges each recipe's
    reconciliation into freshly locked status.json ONLY if the affected worker, reservation,
    cancellation flag, and session ID still match what was observed.
    """
    def _active_workers_dead(entry: dict[str, Any], rid_val: str) -> bool:
        wd_dead = not _pid_matches(
            entry.get("watchdog_pid"), entry.get("watchdog_pid_start"), "watchdog", rid=rid_val
        )
        tpid = entry.get("tunnel_pid")
        tun_dead = tpid is not None and not _pid_matches(
            tpid,
            entry.get("tunnel_pid_start"),
            "tunnel",
            rid=rid_val,
            session_id=entry.get("session_id"),
            internal_port=entry.get("internal_port"),
        )
        return wd_dead or tun_dead

    snapshot = load_cloud_status()
    candidates: list[tuple[str, dict[str, Any], str]] = []
    for rid, m in (snapshot.get("models") or {}).items():
        if not isinstance(m, dict):
            continue
        unit = m.get("unit")
        dead_activating = unit in ("activating", "deactivating") and m.get("runner_pid") is not None and not _pid_matches(
            m.get("runner_pid"), m.get("runner_pid_start"), "runner", rid=rid
        )
        dead_deactivating = (
            unit == "deactivating"
            and m.get("runner_pid") is None
            and not _pid_matches(m.get("stopper_pid"), m.get("stopper_pid_start"), "stopper", rid=rid)
        )
        dead_active = unit == "active" and _active_workers_dead(m, rid)
        pending_stop_failed = (
            unit == "failed"
            and m.get("phase") == "stop_failed"
            and bool(m.get("session_id"))
            and m.get("runner_pid") is None
            and m.get("stopper_pid") is None
        )
        if dead_activating:
            candidates.append((rid, dict(m), "activating"))
        elif dead_deactivating:
            candidates.append((rid, dict(m), "deactivating"))
        elif dead_active:
            candidates.append((rid, dict(m), "active"))
        elif pending_stop_failed:
            candidates.append((rid, dict(m), "stop_failed"))

    for rid, observed, kind_dead in candidates:
        expected_unit = observed.get("unit")
        expected_sid = observed.get("session_id")
        expected_res = observed.get("reservation_id")
        expected_runner = (observed.get("runner_pid"), observed.get("runner_pid_start"))
        expected_stopper = (observed.get("stopper_pid"), observed.get("stopper_pid_start"))
        expected_watchdog = (observed.get("watchdog_pid"), observed.get("watchdog_pid_start"))
        expected_tunnel = (observed.get("tunnel_pid"), observed.get("tunnel_pid_start"))
        expected_cancel = bool(observed.get("cancel_requested"))
        pid = observed.get("provider")

        stop_ok = True
        stop_err = ""
        if expected_sid and pid:
            try:
                get_driver(str(pid)).stop(str(expected_sid))
                _notify(
                    f"{observed.get('name', rid)} cleaned up",
                    f"Stopped orphaned {str(pid).upper()} session after restart.",
                )
            except Exception as exc:
                stop_ok = False
                stop_err = str(exc) or "Remote stop failed"
        elif kind_dead == "activating" and expected_cancel:
            stop_ok = False
            stop_err = "Allocation worker exited before confirming cancellation; check provider sessions"

        def _commit_one(rec: dict[str, Any]) -> None:
            models = rec.setdefault("models", {})
            cur = models.get(rid)
            if not isinstance(cur, dict):
                if expected_sid and not stop_ok and pid:
                    bucket = rec.setdefault("unconfirmed_sessions", {})
                    bucket[str(expected_sid)] = {
                        "session_id": str(expected_sid),
                        "provider": str(pid),
                        "recipe": rid,
                        "error": stop_err,
                        "recorded_ms": int(time.time() * 1000),
                    }
                    return
                raise NoOpMutation()

            same_identity = (
                cur.get("unit") == expected_unit
                and cur.get("session_id") == expected_sid
                and cur.get("reservation_id") == expected_res
                and (cur.get("runner_pid"), cur.get("runner_pid_start")) == expected_runner
                and (cur.get("stopper_pid"), cur.get("stopper_pid_start")) == expected_stopper
                and (cur.get("watchdog_pid"), cur.get("watchdog_pid_start")) == expected_watchdog
                and (cur.get("tunnel_pid"), cur.get("tunnel_pid_start")) == expected_tunnel
                and bool(cur.get("cancel_requested")) == expected_cancel
            )
            still_dead = (
                (
                    kind_dead == "activating"
                    and cur.get("runner_pid") is not None
                    and not _pid_matches(cur.get("runner_pid"), cur.get("runner_pid_start"), "runner", rid=rid)
                )
                or (
                    kind_dead == "deactivating"
                    and cur.get("runner_pid") is None
                    and not _pid_matches(cur.get("stopper_pid"), cur.get("stopper_pid_start"), "stopper", rid=rid)
                )
                or (
                    kind_dead == "active"
                    and _active_workers_dead(cur, rid)
                )
                or (
                    kind_dead == "stop_failed"
                    and cur.get("unit") == "failed"
                    and cur.get("phase") == "stop_failed"
                    and bool(cur.get("session_id"))
                )
            )
            if not (same_identity and still_dead):
                if expected_sid and not stop_ok and pid and cur.get("session_id") != expected_sid:
                    bucket = rec.setdefault("unconfirmed_sessions", {})
                    bucket[str(expected_sid)] = {
                        "session_id": str(expected_sid),
                        "provider": str(pid),
                        "recipe": rid,
                        "error": stop_err,
                        "recorded_ms": int(time.time() * 1000),
                    }
                    return
                raise NoOpMutation()

            if kind_dead == "active":
                _terminate_worker(cur, "watchdog_pid", "watchdog", rid=rid)
                _terminate_worker(cur, "tunnel_pid", "tunnel", rid=rid)

            updated = dict(cur)
            updated["progress"] = None
            updated["runner_pid"] = None
            updated["runner_pid_start"] = None
            updated["stopper_pid"] = None
            updated["stopper_pid_start"] = None
            updated["watchdog_pid"] = None
            updated["watchdog_pid_start"] = None
            updated["tunnel_pid"] = None
            updated["tunnel_pid_start"] = None
            updated["since_ms"] = None
            updated["cancel_requested"] = False
            updated["reservation_id"] = None
            if stop_ok:
                updated["unit"] = "inactive"
                updated["phase"] = "stopped"
                updated["session_id"] = None
                updated["cloud"] = None
                updated["error"] = ""
                if expected_sid and isinstance(rec.get("unconfirmed_sessions"), dict):
                    rec["unconfirmed_sessions"].pop(str(expected_sid), None)
            else:
                updated["unit"] = "failed"
                updated["phase"] = "stop_failed"
                updated["error"] = f"Stop unconfirmed: {stop_err}"
            models[rid] = updated

        mutate_cloud_status(_commit_one, sync_bridge=True)

    return load_cloud_status()


def _load_live_pricing(auth_map: dict[str, tuple[bool, str]] | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """Load cached live GPU pricing/stock per provider (hydrating once if missing & authed)."""
    pricing: dict[str, dict[str, dict[str, Any]]] = {}
    for pid, driver_cls in DRIVERS.items():
        if not callable(getattr(driver_cls, "list_gpus", None)):
            continue
        cached = load_provider_gpu_cache(pid)
        if not cached and auth_map is not None:
            authed, _ = auth_map.get(pid, (False, ""))
            if authed:
                try:
                    drv = get_driver(pid)
                    gpus = drv.list_gpus()  # type: ignore[attr-defined]
                    if isinstance(gpus, list) and gpus:
                        save_provider_gpu_cache(pid, gpus)
                        cached = load_provider_gpu_cache(pid)
                except Exception:
                    pass
        if cached:
            pricing[pid] = cached
    return pricing


def _refresh_list(catalog: CloudCatalog, _status: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    fresh = _reconcile_stale_pids()
    auth_map, eligible_map = _probe_providers()
    live_pricing = _load_live_pricing(auth_map)
    entries = catalog.list_entries(
        auth_map,
        fresh.get("models") or {},
        eligible_by_provider=eligible_map,
        live_pricing_by_provider=live_pricing,
    )
    save_cloud_list(entries)
    return entries


def cmd_login(args: argparse.Namespace) -> int:
    driver = get_driver(args.provider)
    try:
        if getattr(args, "key_stdin", False):
            if not getattr(driver, "supports_api_key_login", False):
                raise DriverError(f"{driver.display_name} does not support API key sign-in.")
            raw_key = sys.stdin.readline().strip()
            if not raw_key:
                raise DriverError("API key cannot be empty.")
            driver.login(api_key=raw_key)  # type: ignore[call-arg]
        else:
            driver.login()
    except DriverError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    catalog = load_catalog()
    status = load_cloud_status()
    _refresh_list(catalog, status)
    collector = ENGINE_DIR / f"collector_{driver.id}.py"
    if collector.is_file():
        try:
            subprocess.run(
                [sys.executable, str(collector), "--write", "--force"],
                capture_output=True,
                timeout=20,
                check=False,
            )
        except Exception:
            pass
    print(f"Signed in to {driver.display_name}")
    return 0


def cmd_gpus(args: argparse.Namespace) -> int:
    driver = get_driver(args.provider)
    list_fn = getattr(driver, "list_gpus", None)
    if not callable(list_fn):
        print(f"Error: Provider '{driver.id}' does not expose a live GPU catalog.", file=sys.stderr)
        return 1
    try:
        gpus = list_fn()
    except DriverError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(gpus, indent=2))
        return 0
    if not gpus:
        print(f"No GPUs returned by {driver.display_name}.")
        return 0
    print(f"{'GPU':<34} {'VRAM':>6} {'Secure':>8} {'Comm':>8} {'Spot':>8} {'Stock':<10}")
    print("-" * 80)
    for g in gpus:
        sec = f"${g['secure_price']:.2f}" if isinstance(g.get("secure_price"), (int, float)) else "-"
        com = f"${g['community_price']:.2f}" if isinstance(g.get("community_price"), (int, float)) else "-"
        spot_val = g.get("minimum_bid_price")
        if not isinstance(spot_val, (int, float)):
            spot_val = g.get("community_spot_price") or g.get("secure_spot_price")
        spot = f"${spot_val:.2f}" if isinstance(spot_val, (int, float)) else "-"
        stock = str(g.get("stock_status") or "-")
        print(f"{g['display_name']:<34} {str(g['memory_gb']) + 'GB':>6} {sec:>8} {com:>8} {spot:>8} {stock:<10}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    status = load_cloud_status()
    entries = _refresh_list(catalog, status)
    if args.json:
        print(json.dumps(entries, indent=2))
        return 0
    for e in entries:
        mark = "*" if e["active"] else ("+" if e["available"] else "-")
        rate = f"{e['cost_rate']} {e['cost_unit']}" if e.get("cost_rate") is not None else ""
        print(f"{mark} {e['id']:<30} {e['kind']:<6} {e['provider']}/{e['gpu']:<10} {rate}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    status = load_cloud_status()
    if args.json:
        print(json.dumps(status, indent=2))
        return 0
    models = status.get("models") or {}
    if not models:
        print("No cloud models configured.")
        return 0
    for rid, m in models.items():
        print(f"{rid}: {m.get('unit', 'inactive')} ({m.get('provider')}/{m.get('gpu')}) {m.get('endpoint', '')}")
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    providers = [args.provider] if args.provider else list(DRIVERS.keys())
    out: dict[str, Any] = {}
    for pid in providers:
        driver = get_driver(pid)
        snap = driver.usage()
        out[pid] = {
            "provider": snap.provider,
            "authenticated": snap.authenticated,
            "remaining": snap.remaining,
            "total": snap.total,
            "burn_rate_per_hour": snap.burn_rate_per_hour,
            "unit": snap.unit,
            "eligible_gpus": snap.eligible_gpus,
            "active_sessions": snap.active_sessions,
            "error": snap.error,
            "fetched_ms": int(time.time() * 1000),
        }
    update_cloud_usage(out)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for pid, u in out.items():
            if u["error"]:
                print(f"{pid}: {u['error']}")
            else:
                rem = f"{u['remaining']:.2f}" if isinstance(u["remaining"], (int, float)) else "?"
                rate = f" ({u['burn_rate_per_hour']:.2f} {u['unit']}/h)" if isinstance(u["burn_rate_per_hour"], (int, float)) else ""
                print(f"{pid}: {rem} {u['unit']}{rate}")
    return 0


class _ReservationConflict(RuntimeError):
    """Raised when a recipe already has an active reservation or unconfirmed session."""


class _ReservationLostError(RuntimeError):
    """Raised when a worker's reservation_id is no longer current in status.json."""


def _update_model_entry(
    status: dict[str, Any],
    rid: str,
    patch: dict[str, Any],
    sync_bridge: bool = True,
    *,
    expected_reservation: str | None = None,
    set_last: bool = False,
    reject_if_cancelled: bool = False,
) -> dict[str, Any]:
    def _apply(rec: dict[str, Any]) -> None:
        models = rec.setdefault("models", {})
        current = dict(models.get(rid) or {})
        if expected_reservation is not None and current.get("reservation_id") != expected_reservation:
            raise _ReservationLostError(f"Reservation for {rid} was superseded.")
        if reject_if_cancelled and current.get("cancel_requested"):
            raise _SessionCancelled(f"Cancellation requested for {rid}.")
        current.update(patch)
        models[rid] = current
        if set_last:
            rec["last"] = rid

    updated, _ = mutate_cloud_status(_apply, sync_bridge=sync_bridge)
    return updated


def _reserve_recipe(rid: str, base_entry: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Atomically check for active/unconfirmed work and reserve `rid` under status.lock."""
    reservation_id = secrets.token_hex(12)

    def _claim(rec: dict[str, Any]) -> None:
        models = rec.setdefault("models", {})
        existing = models.get(rid)
        if isinstance(existing, dict):
            prev_sid = existing.get("session_id")
            if prev_sid:
                raise _ReservationConflict(
                    f"Previous session {prev_sid} has not been confirmed stopped; refusing to replace it."
                )
            if existing.get("unit") == "activating" and _pid_matches(
                existing.get("runner_pid"), existing.get("runner_pid_start"), "runner", rid=rid
            ):
                raise _ReservationConflict(f"{rid} is already starting.")
            if existing.get("unit") == "deactivating":
                raise _ReservationConflict(f"{rid} is currently stopping.")
        entry = dict(base_entry)
        entry["reservation_id"] = reservation_id
        models[rid] = entry

    updated, _ = mutate_cloud_status(_claim, sync_bridge=True)
    return updated, reservation_id


def _record_unconfirmed_session(session_id: str, provider_id: str, rid: str, err: str) -> None:
    """Persist an orphaned unconfirmed session handle separately so it is never lost."""
    def _save(rec: dict[str, Any]) -> None:
        bucket = rec.setdefault("unconfirmed_sessions", {})
        bucket[session_id] = {
            "session_id": session_id,
            "provider": provider_id,
            "recipe": rid,
            "error": err,
            "recorded_ms": int(time.time() * 1000),
        }

    mutate_cloud_status(_save, sync_bridge=False)


def cmd_use(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    rid = args.recipe

    if rid == "best":
        kind = args.kind or "text"
        entries = _refresh_list(catalog, load_cloud_status())
        pick = next((e for e in entries if e["kind"] == kind and e["available"] and e["best"]), None)
        if not pick:
            pick = next((e for e in entries if e["kind"] == kind and e["available"]), None)
        if not pick:
            print(f"Error: No available cloud recipe for kind '{kind}'", file=sys.stderr)
            return 1
        rid = pick["id"]

    recipe = catalog.recipes.get(rid)
    if not recipe:
        print(f"Error: Unknown cloud recipe '{rid}'", file=sys.stderr)
        return 1

    live_pricing = _load_live_pricing()
    if not live_pricing.get(args.provider or ""):
        # Hydrate live catalog once for providers that expose live pricing/stock (e.g. RunPod)
        # so multi-GPU recipes rank confirmed in-stock GPUs ahead of unlisted/out-of-stock ones.
        target_prov = str(args.provider or (catalog.targets_for(rid)[0]["provider"] if catalog.targets_for(rid) else "")).lower()
        if target_prov:
            live_pricing = _load_live_pricing({target_prov: (True, "")})
    targets = catalog.targets_for(rid, provider=args.provider, live_pricing_by_provider=live_pricing)
    if not targets:
        print(f"Error: Recipe '{rid}' has no target for provider '{args.provider}'", file=sys.stderr)
        return 1
    target = targets[0]

    runtime_id = str(recipe.get("runtime", ""))
    runtime = catalog.runtimes.get(runtime_id)
    if not runtime:
        print(f"Error: Unknown runtime '{runtime_id}' for recipe '{rid}'", file=sys.stderr)
        return 1

    def _guard_existing_session(cur_status: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """Block starting a new session if this recipe still holds an active or unconfirmed remote session."""
        existing = (cur_status.get("models") or {}).get(rid)
        if not isinstance(existing, dict):
            return True, cur_status
        if existing.get("unit") == "deactivating" or existing.get("cancel_requested"):
            print(f"Error: {rid} has a pending stop/cancellation; wait for it to finish.", file=sys.stderr)
            return False, cur_status
        if existing.get("unit") == "activating" and _pid_matches(
            existing.get("runner_pid"), existing.get("runner_pid_start"), "runner", rid=rid
        ):
            print(f"Error: {rid} is already starting.", file=sys.stderr)
            return False, cur_status
        prev_sid = existing.get("session_id")
        if prev_sid:
            ok, stop_err = _stop_one(rid, cur_status)
            cur_status = load_cloud_status()
            if not ok:
                msg = f"Previous session {prev_sid} could not be confirmed stopped ({stop_err}); refusing to replace it."
                print(f"Error: {msg}", file=sys.stderr)
                _notify(
                    f"{existing.get('name', rid)} previous session still active",
                    msg,
                    urgency="critical",
                    glyph="󰀪",
                    image=_provider_icon_path(str(existing.get("provider") or target["provider"])),
                )
                return False, cur_status
        return True, cur_status

    ok_to_start, status = _guard_existing_session(load_cloud_status())
    if not ok_to_start:
        return 1

    if args.detach:
        cmd = [sys.executable, str(Path(__file__).resolve()), "use", rid]
        if args.provider:
            cmd += ["--provider", args.provider]
        if args.idle_stop_minutes is not None:
            cmd += ["--idle-stop-minutes", str(args.idle_stop_minutes)]
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return 0

    provider_id = str(target["provider"])
    gpu = str(target["gpu"])
    driver = get_driver(provider_id)
    variant = catalog.default_variant(recipe)
    measured = catalog.measurement_for(target)
    local_port = int((recipe.get("tunnel") or {}).get("local_port") or runtime.get("port") or 18100)
    remote_port = int(runtime.get("port") or local_port)
    idle_mins = (
        args.idle_stop_minutes
        if args.idle_stop_minutes is not None
        else int((recipe.get("tunnel") or {}).get("idle_stop_minutes", 15))
    )
    kind = catalog.recipe_kind(recipe)
    endpoint = f"http://127.0.0.1:{local_port}" if kind in ("image", "video", "music") else f"http://127.0.0.1:{local_port}/v1"

    ok_to_start, status = _guard_existing_session(load_cloud_status())
    if not ok_to_start:
        return 1
    now_ms = int(time.time() * 1000)
    base_entry: dict[str, Any] = {
        "recipe": rid,
        "name": str(recipe.get("name", rid)),
        "kind": kind,
        "edit": bool(recipe.get("edit", False)),
        "vocals": bool(recipe.get("vocals", True)) if kind == "music" else False,
        "vendor": str(recipe.get("vendor", provider_id)),
        "runtime": runtime_id,
        "provider": provider_id,
        "gpu": gpu,
        "cost_rate": target.get("cost_rate"),
        "cost_unit": str(target.get("cost_unit", "CU/h")),
        "ctx": variant.get("ctx"),
        "memory_gib": measured.get("memory_gib", variant.get("peak_gpu_gib")),
        "decode_tok_s": measured.get("decode_tok_s"),
        "reasoning": bool(recipe.get("reasoning", False)),
        "input": list(recipe.get("input") or ["text"]),
        "port": local_port,
        "endpoint": endpoint,
        "unit": "activating",
        "phase": "allocating",
        "progress": 0.05,
        "error": "",
        "runner_pid": os.getpid(),
        "runner_pid_start": _proc_starttime(os.getpid()),
        "log_path": str(cloud_state_dir() / "logs" / f"{rid}.log"),
        "since_ms": now_ms,
        "expected_load_seconds": int(target.get("cold_start_s", 600)),
        "expected_stop_seconds": 10,
        "idle_stop_minutes": idle_mins,
        "observed": {
            "decode_tok_s": measured.get("decode_tok_s"),
            "prefill_tok_s": measured.get("prefill_tok_s"),
            "ram_used_gib": measured.get("memory_gib", variant.get("peak_gpu_gib")),
        },
    }
    video_cfg = recipe.get("video") if isinstance(recipe.get("video"), dict) else None
    if kind == "video" and video_cfg and isinstance(video_cfg.get("max_seconds"), (int, float)):
        base_entry["max_seconds"] = int(video_cfg["max_seconds"])
    try:
        status, reservation_id = _reserve_recipe(rid, {**base_entry, "cancel_requested": False})
    except _ReservationConflict as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cancel_flag = [False]

    def _on_cancel_signal(_signum: int, _frame: Any) -> None:
        cancel_flag[0] = True

    prev_sigterm = signal.signal(signal.SIGTERM, _on_cancel_signal)
    prev_sigint = signal.signal(signal.SIGINT, _on_cancel_signal)

    def _is_cancelled() -> bool:
        if cancel_flag[0]:
            return True
        cur = (load_cloud_status().get("models") or {}).get(rid)
        return isinstance(cur, dict) and bool(cur.get("cancel_requested"))

    def on_progress(phase: str, frac: float | None, detail: str) -> None:
        nonlocal status
        if _is_cancelled():
            return
        status = _update_model_entry(
            status,
            rid,
            {"unit": "activating", "phase": phase, "progress": frac, "phase_detail": detail},
            expected_reservation=reservation_id,
        )

    def on_target_switch(cand: dict[str, Any], round_idx: int, idx: int) -> None:
        nonlocal status
        cand_provider = str(cand["provider"])
        cand_gpu = str(cand["gpu"])
        detail = (
            f"Retrying {cand_provider.upper()} {cand_gpu}"
            if idx == 0 and round_idx > 0
            else f"Falling back to {cand_provider.upper()} {cand_gpu}"
        )
        status = _update_model_entry(
            status,
            rid,
            {
                "provider": cand_provider,
                "gpu": cand_gpu,
                "cost_rate": cand.get("cost_rate"),
                "cost_unit": str(cand.get("cost_unit", "CU/h")),
                "phase_detail": detail,
            },
            expected_reservation=reservation_id,
        )

    session = None
    tunnel = None
    wd_proc = None
    try:
        # Keep the shared local credential strictly on this machine; mint a fresh
        # ephemeral token scoped solely to this remote GPU session.
        ensure_api_key()
        remote_api_key = secrets.token_hex(24)
        session, driver, provider_id, gpu = _allocate_with_wait(
            targets=targets,
            rid=rid,
            on_target_switch=on_target_switch,
            on_progress=on_progress,
            should_cancel=_is_cancelled,
        )
        # Always persist the newly created provider session_id before checking cancellation.
        session_cloud = str((session.meta or {}).get("cloud") or "").upper()
        session_patch: dict[str, Any] = {"session_id": session.session_id, "log_path": session.log_path}
        if session_cloud:
            session_patch["cloud"] = session_cloud
        actual_cost = (session.meta or {}).get("cost_rate")
        if isinstance(actual_cost, (int, float)) and float(actual_cost) > 0:
            session_patch["cost_rate"] = round(float(actual_cost), 2)
        if provider_id == "runpod" and session_cloud == "COMMUNITY":
            session_patch["phase_detail"] = (
                f"Community Cloud fallback ({gpu}) — Secure Cloud out of stock; performance may be degraded"
            )
        status = _update_model_entry(
            status,
            rid,
            session_patch,
            expected_reservation=reservation_id,
        )
        if _is_cancelled():
            raise _SessionCancelled("Stop requested during allocation.")

        if provider_id == "runpod" and session_cloud == "COMMUNITY":
            _notify(
                f"{base_entry['name']} — Community Cloud",
                f"Secure Cloud had no GPUs in stock. Using Community Cloud ({gpu}); download or inference speed may be degraded.",
                urgency="normal",
                image=_provider_icon_path(provider_id),
            )

        bootstrap_recipe = dict(recipe)
        bootstrap_recipe["_idle_stop_minutes"] = idle_mins
        try:
            driver.bootstrap(
                session,
                runtime,
                bootstrap_recipe,
                api_key=remote_api_key,
                on_progress=on_progress,
                should_cancel=_is_cancelled,
            )
        except DriverError as exc:
            if getattr(exc, "cancelled", False) or _is_cancelled():
                raise _SessionCancelled("Stop requested during bootstrap.") from exc
            raise
        if _is_cancelled():
            raise _SessionCancelled("Stop requested during bootstrap.")

        internal_port = _find_free_port()
        tunnel = driver.open_tunnel(session, remote_port=remote_port, local_port=internal_port)
        session.internal_tunnel_port = internal_port
        session.local_port = local_port
        if _is_cancelled():
            raise _SessionCancelled("Stop requested during tunnel setup.")

        # Spawn watchdog process in background to translate local -> session credentials,
        # keep local_port active, and auto-stop on idle (passing session key via stdin pipe, never argv/env).
        wd_proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_watchdog",
                rid,
                "--listen-port",
                str(local_port),
                "--target-port",
                str(internal_port),
                "--idle-stop-minutes",
                str(idle_mins),
                "--remote-key-stdin",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        if wd_proc.stdin is not None:
            try:
                wd_proc.stdin.write((remote_api_key + "\n").encode("utf-8"))
                wd_proc.stdin.flush()
            finally:
                wd_proc.stdin.close()

        status = _update_model_entry(
            status,
            rid,
            {
                "unit": "active",
                "phase": "ready",
                "progress": 1.0,
                "error": "",
                "cancel_requested": False,
                "runner_pid": None,
                "runner_pid_start": None,
                "tunnel_pid": tunnel.pid,
                "tunnel_pid_start": _proc_starttime(tunnel.pid),
                "watchdog_pid": wd_proc.pid,
                "watchdog_pid_start": _proc_starttime(wd_proc.pid),
                "internal_port": internal_port,
                "since_ms": int(time.time() * 1000),
            },
            expected_reservation=reservation_id,
            set_last=True,
            reject_if_cancelled=True,
        )
        _refresh_list(catalog, status)
        if kind in ("image", "video"):
            click_cmd = ["fantasi"]
            hint = "Click to open Fantasi."
        elif kind == "music":
            click_cmd = ["flowtunes"]
            hint = "Click to open Flowtunes."
        else:
            click_cmd = ["omarchy-launch-tui", "--app-id=org.omarchy.agent", str(ENGINE_DIR / "launch_agent.sh"), rid]
            hint = "Click to open agent."
        cloud_suffix = ""
        if provider_id == "runpod" and session_cloud == "COMMUNITY":
            cloud_suffix = " · Community Cloud (degraded speed possible)"
        elif provider_id == "runpod" and session_cloud == "SECURE":
            cloud_suffix = " · Secure Cloud"
        _notify(
            f"{base_entry['name']} ready",
            f"Cloud GPU ({provider_id.upper()} {gpu}{cloud_suffix}) active. {hint}",
            urgency="normal",
            exec_cmd=click_cmd,
            sticky=True,
            image=_provider_icon_path(provider_id),
        )
        print(f"Ready: {rid} at {endpoint} (auto-stop after {idle_mins} min idle)")
        return 0
    except _AllocationCancelled:
        # Confirmed no provider session was created before cancellation.
        try:
            _update_model_entry(
                status,
                rid,
                {
                    "unit": "inactive",
                    "phase": "stopped",
                    "progress": None,
                    "error": "",
                    "cancel_requested": False,
                    "runner_pid": None,
                    "runner_pid_start": None,
                    "reservation_id": None,
                    "session_id": None,
                    "cloud": None,
                    "since_ms": None,
                },
                expected_reservation=reservation_id,
            )
        except _ReservationLostError:
            pass
        return 0
    except _SessionCancelled:
        if wd_proc and wd_proc.pid:
            _terminate_worker(
                {"recipe": rid, "watchdog_pid": wd_proc.pid, "watchdog_pid_start": _proc_starttime(wd_proc.pid)},
                "watchdog_pid",
                "watchdog",
                rid=rid,
            )
        if tunnel and tunnel.pid:
            _terminate_worker(
                {
                    "recipe": rid,
                    "session_id": session.session_id if session else None,
                    "internal_port": session.internal_tunnel_port if session else None,
                    "tunnel_pid": tunnel.pid,
                    "tunnel_pid_start": _proc_starttime(tunnel.pid),
                },
                "tunnel_pid",
                "tunnel",
                rid=rid,
            )
        stop_ok = True
        stop_err = ""
        if session is not None:
            try:
                driver.stop(session.session_id)
            except Exception as stop_exc:
                stop_ok = False
                stop_err = str(stop_exc) or "Remote stop failed"
        cancel_patch: dict[str, Any] = {
            "unit": "inactive" if stop_ok else "failed",
            "phase": "stopped" if stop_ok else "stop_failed",
            "progress": None,
            "error": "" if stop_ok else f"Stop unconfirmed: {stop_err}",
            "cancel_requested": False,
            "runner_pid": None,
            "runner_pid_start": None,
            "stopper_pid": None,
            "stopper_pid_start": None,
            "tunnel_pid": None,
            "tunnel_pid_start": None,
            "watchdog_pid": None,
            "watchdog_pid_start": None,
            "reservation_id": None,
            "since_ms": None,
        }
        if stop_ok:
            cancel_patch["session_id"] = None
        try:
            _update_model_entry(status, rid, cancel_patch, expected_reservation=reservation_id)
        except _ReservationLostError:
            if session is not None and not stop_ok:
                _record_unconfirmed_session(session.session_id, provider_id, rid, stop_err)
        return 0 if stop_ok else 1
    except Exception as exc:
        err = " ".join(str(exc).split())
        if len(err) > 100:
            err = err[:97] + "..."
        if wd_proc and wd_proc.pid:
            _terminate_worker(
                {"recipe": rid, "watchdog_pid": wd_proc.pid, "watchdog_pid_start": _proc_starttime(wd_proc.pid)},
                "watchdog_pid",
                "watchdog",
                rid=rid,
            )
        if tunnel and tunnel.pid:
            _terminate_worker(
                {
                    "recipe": rid,
                    "session_id": session.session_id if session else None,
                    "internal_port": session.internal_tunnel_port if session else None,
                    "tunnel_pid": tunnel.pid,
                    "tunnel_pid_start": _proc_starttime(tunnel.pid),
                },
                "tunnel_pid",
                "tunnel",
                rid=rid,
            )
        uncertain_sid = getattr(exc, "uncertain_session_id", None) if session is None else None
        if uncertain_sid:
            _record_unconfirmed_session(str(uncertain_sid), provider_id, rid, err)
        session_cleared = session is not None
        if session is not None:
            try:
                driver.stop(session.session_id)
            except Exception as stop_exc:
                session_cleared = False
                err = f"{err} (remote stop unconfirmed: {stop_exc})"
                _record_unconfirmed_session(session.session_id, provider_id, rid, err)
        fail_patch: dict[str, Any] = {
            "unit": "failed",
            "phase": "failed" if (session is None or session_cleared) and not uncertain_sid else "stop_failed",
            "error": err,
            "cancel_requested": False,
            "runner_pid": None,
            "runner_pid_start": None,
            "reservation_id": None,
            "since_ms": None,
        }
        if uncertain_sid:
            fail_patch["session_id"] = str(uncertain_sid)
        # Only clear session_id when a newly allocated session was confirmed stopped;
        # never wipe any pre-existing unconfirmed session handle on failure.
        if session is not None and session_cleared:
            fail_patch["session_id"] = None
        try:
            _update_model_entry(status, rid, fail_patch, expected_reservation=reservation_id)
        except _ReservationLostError:
            if session is not None and not session_cleared:
                _record_unconfirmed_session(session.session_id, provider_id, rid, err)
        _notify(
            f"{base_entry['name']} failed",
            err,
            urgency="critical",
            glyph="󰀪",
            image=_provider_icon_path(provider_id),
            exec_cmd=[
                "omarchy-launch-floating-terminal-with-presentation",
                f"python3 -B {str(Path(__file__).resolve())} logs {rid}",
            ],
        )
        print(f"Error: {err}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def _stop_one(
    rid: str,
    status: dict[str, Any],
    *,
    cancel_wait_s: float = 3.0,
    confirm_clear: bool = False,
) -> tuple[bool, str]:
    stop_token = secrets.token_hex(8)

    def _begin_stop(rec: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        models = rec.setdefault("models", {})
        cur = models.get(rid)
        if not isinstance(cur, dict):
            return "absent", None
        snapshot = dict(cur)
        # If an allocation/startup worker is still running, never SIGTERM it mid-provision
        # or clear its reservation: request cooperative cancellation and keep cancellation
        # pending until the worker records & stops any created session (or confirms none).
        runner_alive = cur.get("unit") in ("activating", "deactivating") and _pid_matches(
            cur.get("runner_pid"), cur.get("runner_pid_start"), "runner", rid=rid
        )
        if runner_alive:
            cur = dict(cur)
            cur["cancel_requested"] = True
            cur["unit"] = "deactivating"
            cur["phase"] = "cancelling"
            models[rid] = cur
            return "cancel_pending", snapshot

        stopper_alive = (
            cur.get("unit") == "deactivating"
            and cur.get("stopper_pid") is not None
            and cur.get("stopper_pid") != os.getpid()
            and _pid_matches(cur.get("stopper_pid"), cur.get("stopper_pid_start"), "stopper", rid=rid)
        )
        if stopper_alive:
            return "cancel_pending", snapshot

        cur = dict(cur)
        cur["unit"] = "deactivating"
        cur["cancel_requested"] = False
        cur["reservation_id"] = stop_token
        cur["stopper_pid"] = os.getpid()
        cur["stopper_pid_start"] = _proc_starttime(os.getpid())
        cur["since_ms"] = int(time.time() * 1000)
        models[rid] = cur
        return "stop_now", snapshot

    status, (action, entry) = mutate_cloud_status(_begin_stop, sync_bridge=True)
    if action == "absent" or not isinstance(entry, dict):
        return True, ""

    if action == "cancel_pending":
        deadline = time.monotonic() + max(0.0, cancel_wait_s)
        while time.monotonic() < deadline:
            cur = (load_cloud_status().get("models") or {}).get(rid)
            if not isinstance(cur, dict):
                return True, ""
            if cur.get("unit") == "inactive" and not cur.get("session_id") and not cur.get("cancel_requested"):
                return True, ""
            if cur.get("unit") == "failed":
                return False, str(cur.get("error") or "Remote stop unconfirmed")
            time.sleep(0.15)
        return False, "Cancellation pending — waiting for in-flight allocation to finish and confirm stop"

    _terminate_worker(entry, "watchdog_pid", "watchdog", rid=rid)
    _terminate_worker(entry, "tunnel_pid", "tunnel", rid=rid)

    session_id = entry.get("session_id")
    provider_id = entry.get("provider")
    stop_ok = True
    stop_err = ""
    if session_id and provider_id:
        try:
            get_driver(str(provider_id)).stop(str(session_id))
        except Exception as exc:
            if confirm_clear and str(session_id).startswith("name:") and getattr(exc, "uncertain_not_found", False):
                stop_ok = True
            else:
                stop_ok = False
                stop_err = str(exc) or "Remote stop failed"

    if stop_ok:
        try:
            _update_model_entry(
                status,
                rid,
                {
                    "unit": "inactive",
                    "phase": "stopped",
                    "progress": None,
                    "error": "",
                    "cancel_requested": False,
                    "runner_pid": None,
                    "runner_pid_start": None,
                    "stopper_pid": None,
                    "stopper_pid_start": None,
                    "tunnel_pid": None,
                    "tunnel_pid_start": None,
                    "watchdog_pid": None,
                    "watchdog_pid_start": None,
                    "reservation_id": None,
                    "session_id": None,
                    "cloud": None,
                    "since_ms": None,
                },
                expected_reservation=stop_token,
            )
        except _ReservationLostError:
            pass
        if session_id:
            def _clear_unconfirmed(rec: dict[str, Any]) -> None:
                bucket = rec.get("unconfirmed_sessions")
                if not isinstance(bucket, dict) or str(session_id) not in bucket:
                    raise NoOpMutation()
                bucket.pop(str(session_id), None)

            mutate_cloud_status(_clear_unconfirmed, sync_bridge=False)
        return True, ""

    # Preserve session_id and surface the failure so the user can retry stopping a billable session.
    try:
        _update_model_entry(
            status,
            rid,
            {
                "unit": "failed",
                "phase": "stop_failed",
                "progress": None,
                "error": f"Stop unconfirmed: {stop_err}",
                "cancel_requested": False,
                "runner_pid": None,
                "runner_pid_start": None,
                "stopper_pid": None,
                "stopper_pid_start": None,
                "tunnel_pid": None,
                "tunnel_pid_start": None,
                "watchdog_pid": None,
                "watchdog_pid_start": None,
                "reservation_id": None,
                "since_ms": None,
            },
            expected_reservation=stop_token,
        )
    except _ReservationLostError:
        if session_id and provider_id:
            _record_unconfirmed_session(str(session_id), str(provider_id), rid, stop_err)
    return False, stop_err


def _retry_unconfirmed_sessions(rid_filter: set[str] | None = None, *, confirm_clear: bool = False) -> bool:
    """Retry stopping any orphaned unconfirmed sessions saved under status['unconfirmed_sessions']."""
    cur = load_cloud_status()
    bucket = dict(cur.get("unconfirmed_sessions") or {})
    if not bucket:
        return True
    all_ok = True
    cleared: list[str] = []
    for sid, info in bucket.items():
        if not isinstance(info, dict):
            continue
        if rid_filter is not None and info.get("recipe") not in rid_filter:
            continue
        pid = info.get("provider")
        if not pid:
            continue
        try:
            get_driver(str(pid)).stop(str(sid))
            cleared.append(sid)
        except Exception as exc:
            if confirm_clear and str(sid).startswith("name:") and getattr(exc, "uncertain_not_found", False):
                cleared.append(sid)
            else:
                all_ok = False
                print(f"Error: Failed to confirm stop for orphaned session {sid}: {exc}", file=sys.stderr)
    if cleared:
        def _drop_cleared(rec: dict[str, Any]) -> None:
            b = rec.get("unconfirmed_sessions")
            if isinstance(b, dict):
                for sid in cleared:
                    b.pop(sid, None)
        mutate_cloud_status(_drop_cleared, sync_bridge=False)
    return all_ok


def cmd_stop(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    status = load_cloud_status()
    confirm_clear = bool(getattr(args, "confirm_clear", False))
    targets = args.recipes or [
        rid
        for rid, m in (status.get("models") or {}).items()
        if isinstance(m, dict)
        and (
            m.get("unit") in ("active", "activating", "deactivating")
            or (m.get("unit") == "failed" and m.get("session_id"))
        )
    ]
    failed = False
    for rid in targets:
        ok, err = _stop_one(rid, load_cloud_status(), confirm_clear=confirm_clear)
        if not ok:
            failed = True
            print(f"Error: Failed to confirm stop for {rid}: {err}", file=sys.stderr)
    if not _retry_unconfirmed_sessions(set(args.recipes) if args.recipes else None, confirm_clear=confirm_clear):
        failed = True
    _refresh_list(catalog, load_cloud_status())
    return 1 if failed else 0


def cmd_remove(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    status = load_cloud_status()
    ok, err = _stop_one(args.recipe, status)
    if not ok or not _retry_unconfirmed_sessions({args.recipe}):
        print(f"Error: Cannot remove {args.recipe} while remote session termination is unconfirmed: {err}", file=sys.stderr)
        _refresh_list(catalog, load_cloud_status())
        return 1

    def _remove_if_safe(rec: dict[str, Any]) -> bool:
        models = rec.setdefault("models", {})
        cur = models.get(args.recipe)
        if isinstance(cur, dict) and (cur.get("session_id") or cur.get("unit") in ("activating", "deactivating")):
            return False
        models.pop(args.recipe, None)
        if rec.get("last") == args.recipe:
            rec["last"] = None
        return True

    status, removed = mutate_cloud_status(_remove_if_safe, sync_bridge=True)
    if not removed:
        print(f"Error: Cannot remove {args.recipe} while another start/stop is active.", file=sys.stderr)
        _refresh_list(catalog, status)
        return 1
    _refresh_list(catalog, status)
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    status = load_cloud_status()
    entry = (status.get("models") or {}).get(args.recipe) or {}
    printed = False
    log_path = entry.get("log_path") or str(cloud_state_dir() / "logs" / f"{args.recipe}.log")
    if log_path and Path(log_path).is_file():
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
        if lines:
            print("\n".join(lines[-args.lines :]))
            printed = True
    if not printed:
        err = str(entry.get("error") or "").strip()
        if err:
            print(f"Last error: {err}")
            printed = True
        colab_log = Path.home() / ".config" / "colab-cli" / "colab.log"
        if colab_log.is_file():
            tail = colab_log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            if tail:
                print("\n--- ~/.config/colab-cli/colab.log ---")
                print("\n".join(tail))
                printed = True
    if not printed:
        print(f"No logs found yet for {args.recipe}.")
    return 0


def cmd_overlay(args: argparse.Namespace) -> int:
    status = load_cloud_status()
    rid = args.recipe or status.get("last")
    if not rid:
        print("Error: No active cloud model", file=sys.stderr)
        return 1
    try:
        if args.harness == "pi":
            path, provider, model = write_pi_overlay(rid, status)
        elif args.harness == "opencode":
            path, provider, model = write_opencode_overlay(rid, status)
        else:
            print(f"Error: Unsupported harness '{args.harness}'", file=sys.stderr)
            return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(path)
    print(provider)
    print(model)
    return 0


def cmd_hold(args: argparse.Namespace) -> int:
    hold_dir = cloud_state_dir() / "holds" / args.recipe
    hold_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    start = _proc_starttime(pid)
    marker = hold_dir / str(pid)
    marker.write_text(f"{pid}:{start}\n" if start is not None else f"{pid}\n", encoding="utf-8")
    try:
        sys.stdin.read()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            marker.unlink()
        except OSError:
            pass
    return 0


def cmd_watchdog(args: argparse.Namespace) -> int:
    status = load_cloud_status()
    entry = (status.get("models") or {}).get(args.recipe) or {}
    name = str(entry.get("name") or args.recipe)
    kind = str(entry.get("kind") or "text")
    hold_dir = cloud_state_dir() / "holds" / args.recipe
    local_status_path = local_state_dir() / "status.json"
    last_local_mtime = [0.0]

    def keep_bridge_synced() -> None:
        # Fantasi/Flowtunes run `omarchy-models refresh --quiet` on open, which
        # overwrites agent-local/status.json. Re-merge immediately if our entry vanished.
        if kind not in ("image", "video", "music"):
            return
        try:
            mtime = local_status_path.stat().st_mtime
        except OSError:
            mtime = -1.0
        if mtime == last_local_mtime[0]:
            return
        try:
            data = json.loads(local_status_path.read_text(encoding="utf-8")) if local_status_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            data = {}
        if args.recipe not in (data.get("models") or {}):
            mutate_cloud_status(lambda _rec: None, sync_bridge=True)
        try:
            last_local_mtime[0] = local_status_path.stat().st_mtime
        except OSError:
            pass

    provider_id = str(entry.get("provider") or "colab")
    provider_icon = _provider_icon_path(provider_id)

    def handle_warn(remaining_s: float) -> None:
        mins = max(1, int(round(remaining_s / 60.0)))
        _notify(
            f"{name} idle — stopping soon",
            f"No requests received. GPU will shut down in {mins} min to save units.",
            image=provider_icon,
        )

    def handle_idle() -> None:
        ok, err = _stop_one(args.recipe, load_cloud_status())
        if ok:
            _notify(
                f"{name} stopped (idle)",
                "Cloud GPU was shut down automatically after inactivity.",
                image=provider_icon,
            )
        else:
            _notify(
                f"{name} idle stop failed",
                f"Remote GPU may still be billing ({err}). Click Stop to retry.",
                urgency="critical",
                glyph="󰀪",
                image=provider_icon,
            )

    remote_api_key = ""
    if getattr(args, "remote_key_stdin", False):
        remote_api_key = sys.stdin.readline().strip()
    _, local_api_key = ensure_api_key()

    tunnel_ticks = [0]
    my_pid = os.getpid()

    def on_watchdog_tick() -> None:
        keep_bridge_synced()
        tunnel_ticks[0] += 1
        if tunnel_ticks[0] % 5 != 0:
            return
        cur_entry = (load_cloud_status().get("models") or {}).get(args.recipe) or {}
        if cur_entry.get("unit") != "active" or cur_entry.get("watchdog_pid") != my_pid:
            return
        tpid = cur_entry.get("tunnel_pid")
        if tpid is None:
            return
        if _pid_matches(
            tpid,
            cur_entry.get("tunnel_pid_start"),
            "tunnel",
            rid=args.recipe,
            session_id=cur_entry.get("session_id"),
            internal_port=cur_entry.get("internal_port"),
        ):
            return
        ok, err = _stop_one(args.recipe, load_cloud_status())
        if ok:
            _notify(
                f"{name} disconnected",
                "Remote GPU session ended (SSH tunnel closed).",
                image=provider_icon,
            )
        else:
            _notify(
                f"{name} disconnected (stop unconfirmed)",
                f"SSH tunnel closed, but remote stop failed ({err}). Click Stop to retry.",
                urgency="critical",
                glyph="󰀪",
                image=provider_icon,
            )
        proxy.stop()

    proxy = IdleWatchdogProxy(
        listen_port=args.listen_port,
        target_port=args.target_port,
        recipe_name=name,
        idle_timeout_s=float(args.idle_stop_minutes) * 60.0,
        on_idle=handle_idle,
        on_warn=handle_warn,
        on_tick=on_watchdog_tick,
        hold_dir=hold_dir,
        poll_interval_s=max(0.05, float(getattr(args, "poll_interval", 1.0))),
        local_api_key=local_api_key if remote_api_key else "",
        remote_api_key=remote_api_key,
    )

    def _sigterm(_signum: int, _frame: Any) -> None:
        proxy.stop()

    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGINT, _sigterm)
    proxy.start()
    proxy.wait()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="omarchy-cloud", description="Run open AI models on on-demand cloud GPUs")
    sub = parser.add_subparsers(dest="command", required=True)

    p_login = sub.add_parser("login", help="Authenticate with a cloud GPU provider")
    p_login.add_argument("provider", nargs="?", default="colab")
    p_login.add_argument("--key-stdin", action="store_true", help="Read API key from stdin (for API-key providers)")
    p_login.set_defaults(func=cmd_login)

    p_gpus = sub.add_parser("gpus", help="List live GPU catalog and pricing for a cloud provider")
    p_gpus.add_argument("provider", nargs="?", default="runpod")
    p_gpus.add_argument("--json", action="store_true")
    p_gpus.set_defaults(func=cmd_gpus)

    p_list = sub.add_parser("list", help="List cloud recipes and availability")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_status = sub.add_parser("status", help="Show configured and active cloud models")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_usage = sub.add_parser("usage", help="Query provider compute unit balance and sessions")
    p_usage.add_argument("provider", nargs="?", default=None)
    p_usage.add_argument("--json", action="store_true")
    p_usage.set_defaults(func=cmd_usage)

    p_use = sub.add_parser("use", help="Provision a cloud GPU and start a model recipe")
    p_use.add_argument("recipe")
    p_use.add_argument("kind", nargs="?", default=None)
    p_use.add_argument("--provider", default=None)
    p_use.add_argument("--detach", action="store_true")
    p_use.add_argument("--idle-stop-minutes", type=int, default=None)
    p_use.set_defaults(func=cmd_use)

    p_start = sub.add_parser("start", help="Alias for use")
    p_start.add_argument("recipe")
    p_start.add_argument("kind", nargs="?", default=None)
    p_start.add_argument("--provider", default=None)
    p_start.add_argument("--detach", action="store_true")
    p_start.add_argument("--idle-stop-minutes", type=int, default=None)
    p_start.set_defaults(func=cmd_use)

    p_stop = sub.add_parser("stop", help="Stop running cloud GPU models")
    p_stop.add_argument("recipes", nargs="*")
    p_stop.add_argument(
        "--confirm-clear",
        action="store_true",
        help="Explicitly resolve an uncertain pod-name record after verifying in the provider dashboard",
    )
    p_stop.set_defaults(func=cmd_stop)

    p_rm = sub.add_parser("remove", help="Stop and remove a cloud model from the panel")
    p_rm.add_argument("recipe")
    p_rm.set_defaults(func=cmd_remove)

    p_logs = sub.add_parser("logs", help="Show cloud model logs")
    p_logs.add_argument("-n", "--lines", type=int, default=100)
    p_logs.add_argument("recipe")
    p_logs.set_defaults(func=cmd_logs)

    p_ov = sub.add_parser("overlay", help="Generate launch overlay for pi or opencode")
    p_ov.add_argument("harness", choices=["pi", "opencode"])
    p_ov.add_argument("recipe", nargs="?", default=None)
    p_ov.set_defaults(func=cmd_overlay)

    p_hold = sub.add_parser("hold", help="Hold a cloud model as in use until stdin closes")
    p_hold.add_argument("recipe")
    p_hold.set_defaults(func=cmd_hold)

    p_wd = sub.add_parser("_watchdog", help=argparse.SUPPRESS)
    p_wd.add_argument("recipe")
    p_wd.add_argument("--listen-port", type=int, required=True)
    p_wd.add_argument("--target-port", type=int, required=True)
    p_wd.add_argument("--idle-stop-minutes", type=int, default=15)
    p_wd.add_argument("--poll-interval", type=float, default=1.0, help=argparse.SUPPRESS)
    p_wd.add_argument("--remote-key-stdin", action="store_true")
    p_wd.set_defaults(func=cmd_watchdog)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
