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
    ) -> list[dict[str, Any]]:
        recipe = self.recipes.get(recipe_id)
        if not recipe:
            return []
        targets = list(recipe.get("target") or [])
        if provider:
            targets = [t for t in targets if str(t.get("provider", "")).lower() == provider.lower()]
        if eligible_gpus:
            allowed = {g.upper() for g in eligible_gpus}
            targets = [t for t in targets if str(t.get("gpu", "")).upper() in allowed]
        return targets

    def target_for(
        self,
        recipe_id: str,
        provider: str | None = None,
        eligible_gpus: list[str] | None = None,
    ) -> dict[str, Any] | None:
        matches = self.targets_for(recipe_id, provider=provider, eligible_gpus=eligible_gpus)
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
        for cls in self.best:
            if (
                str(cls.get("provider", "")).lower() == provider.lower()
                and str(cls.get("gpu", "")).lower() == gpu.lower()
            ):
                picks = cls.get(list_key) or []
                return bool(picks) and str(picks[0]) == recipe_id
        return False

    def list_entries(
        self,
        auth_by_provider: dict[str, tuple[bool, str]],
        active_models: dict[str, dict[str, Any]] | None = None,
        eligible_by_provider: dict[str, list[str]] | None = None,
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
            matched_targets = self.targets_for(rid, provider=provider, eligible_gpus=eligible or None)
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

            entries.append(
                {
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
            )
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
