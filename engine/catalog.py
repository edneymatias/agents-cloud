"""TOML catalog loader mirroring /usr/share/omarchy-local-ai/."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CloudCatalog:
    root: Path
    schema: int
    recipes: dict[str, dict[str, Any]]
    runtimes: dict[str, dict[str, Any]]
    measurements: dict[str, dict[str, Any]]
    best: list[dict[str, Any]]

    def recipe_kind(self, recipe: dict[str, Any]) -> str:
        return str(recipe.get("kind") or "text").strip().lower()

    def targets_for(
        self,
        recipe_id: str,
        provider: str | None = None,
        eligible_gpus: list[str] | None = None,
        live_pricing_by_provider: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        recipe = self.recipes.get(recipe_id)
        if not recipe:
            return []
        targets = [dict(t) for t in (recipe.get("target") or [])]
        if provider:
            targets = [t for t in targets if str(t.get("provider", "")).lower() == provider.lower()]
        if eligible_gpus:
            allowed = {g.upper() for g in eligible_gpus}
            targets = [t for t in targets if str(t.get("gpu", "")).upper() in allowed]
        if live_pricing_by_provider and targets:
            ranked: list[tuple[int, int, float, int, dict[str, Any]]] = []
            any_live = False
            for idx, t in enumerate(targets):
                prov = str(t.get("provider", "")).lower()
                gpu_key = str(t.get("gpu", "")).strip().lower()
                live_map = live_pricing_by_provider.get(prov) or {}
                info = live_map.get(gpu_key)
                # 0 = confirmed in-stock in live catalog, 1 = not present in live catalog, 2 = confirmed out-of-stock.
                stock_rank = 0
                has_secure = True
                if isinstance(info, dict):
                    any_live = True
                    live_rate = info.get("cost_rate")
                    if isinstance(live_rate, (int, float)) and float(live_rate) > 0:
                        t["cost_rate"] = round(float(live_rate), 2)
                    if "secure_price" in info:
                        t["secure_price"] = info.get("secure_price")
                    if "community_price" in info:
                        t["community_price"] = info.get("community_price")
                    if "secure_cloud" in info:
                        has_secure = bool(info.get("secure_cloud"))
                        t["secure_cloud"] = has_secure
                    if "community_cloud" in info:
                        t["community_cloud"] = bool(info.get("community_cloud"))
                    in_stock = bool(info.get("available", True))
                    t["available"] = in_stock
                    stock_rank = 0 if in_stock else 2
                elif live_map:
                    any_live = True
                    stock_rank = 1
                rate_val = t.get("cost_rate")
                eff_rate = float(rate_val) if isinstance(rate_val, (int, float)) and float(rate_val) > 0 else 999999.0
                ranked.append((stock_rank, 0 if has_secure else 1, eff_rate, idx, t))
            if any_live:
                ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                targets = [item[4] for item in ranked]
        return targets

    def target_for(
        self,
        recipe_id: str,
        provider: str | None = None,
        eligible_gpus: list[str] | None = None,
        live_pricing_by_provider: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any] | None:
        matches = self.targets_for(
            recipe_id,
            provider=provider,
            eligible_gpus=eligible_gpus,
            live_pricing_by_provider=live_pricing_by_provider,
        )
        return matches[0] if matches else None

    def measurement_for(self, target: dict[str, Any]) -> dict[str, Any]:
        rel = str(target.get("measured") or "").strip()
        if not rel:
            return {}
        return self.measurements.get(rel, {})

    def default_variant(self, recipe: dict[str, Any]) -> dict[str, Any]:
        variants = recipe.get("variant") or []
        for v in variants:
            if v.get("default"):
                return v
        return variants[0] if variants else {}

    def is_best(self, recipe_id: str, provider: str, gpu: str) -> bool:
        recipe = self.recipes.get(recipe_id)
        if not recipe:
            return False
        kind = self.recipe_kind(recipe)
        list_key = {
            "text": "recipes",
            "image": "images",
            "video": "videos",
            "music": "music",
        }.get(kind, "recipes")
        wildcard_match: bool | None = None
        for cls in self.best:
            if str(cls.get("provider", "")).lower() != provider.lower():
                continue
            cls_gpu = str(cls.get("gpu", "")).strip()
            picks = cls.get(list_key) or []
            if cls_gpu.lower() == gpu.lower():
                if picks:
                    return str(picks[0]) == recipe_id
            elif cls_gpu == "*" and picks:
                wildcard_match = str(picks[0]) == recipe_id
        return bool(wildcard_match)

    def list_entries(
        self,
        auth_by_provider: dict[str, tuple[bool, str]],
        active_models: dict[str, dict[str, Any]] | None = None,
        eligible_by_provider: dict[str, list[str]] | None = None,
        live_pricing_by_provider: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build list.json entries mirroring omarchy-local-ai's list.json contract."""
        active_models = active_models or {}
        eligible_by_provider = eligible_by_provider or {}
        entries: list[dict[str, Any]] = []

        for rid in sorted(self.recipes):
            recipe = self.recipes[rid]
            all_targets = recipe.get("target") or []
            if not all_targets:
                continue
            provider = str(all_targets[0].get("provider", "")).lower()
            eligible = eligible_by_provider.get(provider) or []
            matched_targets = self.targets_for(
                rid,
                provider=provider,
                eligible_gpus=eligible or None,
                live_pricing_by_provider=live_pricing_by_provider,
            )
            target = matched_targets[0] if matched_targets else all_targets[0]
            gpu = str(target.get("gpu", ""))
            runtime_id = str(recipe.get("runtime", ""))
            variant = self.default_variant(recipe)
            measured = self.measurement_for(target)

            authed, reason = auth_by_provider.get(provider, (False, f"Not signed in to {provider}"))
            if authed and eligible and not matched_targets:
                authed = False
                reason = f"GPU {gpu} is not eligible on this {provider} account"
            state = active_models.get(rid) or {}
            unit = str(state.get("unit") or "inactive")

            video_cfg = recipe.get("video") if isinstance(recipe.get("video"), dict) else None
            entry_dict: dict[str, Any] = {
                "id": rid,
                "kind": self.recipe_kind(recipe),
                "edit": bool(recipe.get("edit", False)),
                "vocals": bool(recipe.get("vocals", True)) if self.recipe_kind(recipe) == "music" else False,
                "name": str(recipe.get("name", rid)),
                "runtime": runtime_id,
                "vendor": str(recipe.get("vendor", provider)),
                "architecture": str(recipe.get("architecture", "")),
                "provider": provider,
                "gpu": gpu,
                "cost_rate": target.get("cost_rate"),
                "cost_unit": str(target.get("cost_unit", "CU/h")),
                "cold_start_s": target.get("cold_start_s", 600),
                "warm_start_s": target.get("warm_start_s", 30),
                "installed": rid in active_models,
                "available": bool(authed),
                "reason": "" if authed else reason,
                "best": self.is_best(rid, provider, gpu),
                "active": unit == "active",
                "memory_gib": measured.get("memory_gib", variant.get("peak_gpu_gib")),
                "download_gib": recipe.get("download_gib"),
                "context": variant.get("ctx"),
                "decode_tok_s": measured.get("decode_tok_s"),
                "prefill_tok_s": measured.get("prefill_tok_s"),
            }
            if video_cfg and isinstance(video_cfg.get("max_seconds"), (int, float)):
                entry_dict["max_seconds"] = int(video_cfg["max_seconds"])
            entries.append(entry_dict)
        return entries


def _load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_catalog(root: Path | None = None) -> CloudCatalog:
    base = root or Path(__file__).resolve().parent
    catalog_meta = _load_toml(base / "catalog.toml") if (base / "catalog.toml").is_file() else {"schema": 1}

    recipes: dict[str, dict[str, Any]] = {}
    recipes_dir = base / "recipes"
    if recipes_dir.is_dir():
        for path in sorted(recipes_dir.glob("*.toml")):
            data = _load_toml(path)
            data["id"] = path.stem
            recipes[path.stem] = data

    runtimes: dict[str, dict[str, Any]] = {}
    runtimes_dir = base / "runtimes"
    if runtimes_dir.is_dir():
        for path in sorted(runtimes_dir.glob("*.toml")):
            data = _load_toml(path)
            data["id"] = path.stem
            runtimes[path.stem] = data

    measurements: dict[str, dict[str, Any]] = {}
    meas_dir = base / "measurements"
    if meas_dir.is_dir():
        for path in sorted(meas_dir.glob("*.toml")):
            rel = f"measurements/{path.name}"
            measurements[rel] = _load_toml(path)

    best_classes: list[dict[str, Any]] = []
    best_path = base / "best.toml"
    if best_path.is_file():
        best_classes = list(_load_toml(best_path).get("class") or [])

    return CloudCatalog(
        root=base,
        schema=int(catalog_meta.get("schema", 1)),
        recipes=recipes,
        runtimes=runtimes,
        measurements=measurements,
        best=best_classes,
    )
