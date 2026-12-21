import unittest
from pathlib import Path

from engine.catalog import load_catalog


class TestCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_catalog(Path(__file__).resolve().parent.parent)

    def test_v2_recipes_loaded(self) -> None:
        self.assertIn("inkling-2-mini-colab", self.catalog.recipes)
        self.assertIn("qwen3.8-flash-next-colab", self.catalog.recipes)
        self.assertIn("qwen3.8-27b-colab", self.catalog.recipes)
        self.assertIn("qwen3-14b-colab-t4", self.catalog.recipes)
        self.assertIn("flux2-klein-4b-colab", self.catalog.recipes)
        self.assertIn("ace-step-1.5-turbo-colab", self.catalog.recipes)
        # v0.3.0 RunPod recipes
        for rid in (
            "inkling-2-mini-runpod",
            "qwen3.8-27b-runpod",
            "qwen3.8-flash-next-runpod",
            "qwen3-coder-30b-runpod",
            "ace-step-1.5-turbo-runpod",
            "flux2-klein-4b-runpod",
            "flux1-dev-runpod",
            "qwen-image-20b-runpod",
        ):
            self.assertIn(rid, self.catalog.recipes)
            targets = self.catalog.targets_for(rid, provider="runpod")
            self.assertTrue(targets, f"Missing runpod targets in {rid}")
            self.assertEqual(targets[0].get("cost_unit"), "USD/h")

    def test_eligible_gpu_filtering(self) -> None:
        entries = self.catalog.list_entries(
            {"colab": (True, "")},
            eligible_by_provider={"colab": ["L4", "T4"]},
        )
        by_id = {e["id"]: e for e in entries}
        self.assertFalse(by_id["qwen3.8-flash-next-colab"]["available"])
        self.assertFalse(by_id["inkling-2-mini-colab"]["available"])
        self.assertTrue(by_id["qwen3-coder-30b-colab-l4"]["available"])
        self.assertTrue(by_id["qwen3-14b-colab-t4"]["available"])
        self.assertTrue(by_id["flux2-klein-4b-colab"]["available"])

    def test_v2_runtimes_loaded(self) -> None:
        for rid, recipe in self.catalog.recipes.items():
            rt = recipe["runtime"]
            self.assertIn(rt, self.catalog.runtimes, f"Missing runtime {rt} for {rid}")
            script = self.catalog.runtimes[rt].get("bootstrap_script") or ""
            self.assertTrue(script)
            # v2.0 zero-compile & zero-unpinned-install contract:
            # no remote git builds, cmake, curl-pipe-shell, or pip/unpinned Python package installs.
            self.assertNotIn("git clone", script, f"Found git clone in {rt}")
            self.assertNotIn("git fetch", script, f"Found git fetch in {rt}")
            self.assertNotIn("cmake ", script, f"Found cmake in {rt}")
            self.assertNotRegex(script, r"\|\s*(?:ba)?sh\b", f"Found curl-pipe-shell in {rt}")
            self.assertNotRegex(script, r"\bpip3?\b.*\binstall\b", f"Found pip install in {rt}")
            self.assertNotRegex(script, r"\buv\s+pip\b", f"Found uv pip in {rt}")
            self.assertNotIn("huggingface_hub", script, f"Found huggingface_hub dependency in {rt}")
            # Never pass bearer tokens in curl argv, never use eval, and avoid predictable /tmp paths.
            self.assertNotRegex(script, r"""-H["',\s]+Authorization:\s*Bearer""", f"Found bearer token in curl argv in {rt}")
            self.assertNotRegex(script, r"\beval\s+", f"Found eval in {rt}")
            self.assertNotIn("/tmp/", script, f"Found predictable /tmp/ path in {rt}")
            self.assertIn("sha256sum -c", script, f"Missing SHA-256 verification in {rt}")

    def test_best_recommendations(self) -> None:
        self.assertTrue(self.catalog.is_best("inkling-2-mini-colab", "colab", "G4"))
        self.assertTrue(self.catalog.is_best("inkling-2-mini-colab", "colab", "A100"))
        self.assertTrue(self.catalog.is_best("qwen3-coder-30b-colab-l4", "colab", "L4"))
        self.assertTrue(self.catalog.is_best("qwen3-14b-colab-t4", "colab", "T4"))
        self.assertTrue(self.catalog.is_best("qwen-image-20b-colab", "colab", "G4"))
        self.assertTrue(self.catalog.is_best("ace-step-1.5-turbo-colab", "colab", "G4"))
        # RunPod best recommendations
        self.assertTrue(self.catalog.is_best("inkling-2-mini-runpod", "runpod", "A40"))
        self.assertTrue(self.catalog.is_best("qwen3.8-flash-next-runpod", "runpod", "A100 PCIe"))
        self.assertTrue(self.catalog.is_best("qwen3-coder-30b-runpod", "runpod", "RTX 4090"))
        self.assertTrue(self.catalog.is_best("qwen-image-20b-runpod", "runpod", "RTX 4090"))
        self.assertTrue(self.catalog.is_best("ace-step-1.5-turbo-runpod", "runpod", "RTX 4000 Ada"))
        self.assertTrue(self.catalog.is_best("flux2-klein-4b-runpod", "runpod", "RTX 4000 Ada"))

    def test_list_entries_auth_and_measurements(self) -> None:
        entries = self.catalog.list_entries({"colab": (True, "")})
        by_id = {e["id"]: e for e in entries}
        inkling = by_id["inkling-2-mini-colab"]
        self.assertTrue(inkling["available"])
        self.assertTrue(inkling["best"])
        self.assertEqual(inkling["kind"], "text")
        self.assertEqual(inkling["runtime"], "tensorfold-x86-cuda")
        self.assertEqual(inkling["context"], 131072)

        unauthed = self.catalog.list_entries({"colab": (False, "Sign in first")})
        self.assertTrue(all(not e["available"] for e in unauthed))

    def test_live_pricing_picks_cheapest_in_stock_gpu_and_preserves_best(self) -> None:
        live_pricing = {
            "runpod": {
                "a40": {"cost_rate": 0.45, "available": True},
                "rtx a6000": {"cost_rate": 0.31, "available": True},
                "rtx pro 4500": {"cost_rate": 0.29, "available": False},
                "l40": {"cost_rate": 0.69, "available": True},
            }
        }
        entries = self.catalog.list_entries(
            {"runpod": (True, "")},
            live_pricing_by_provider=live_pricing,
        )
        by_id = {e["id"]: e for e in entries}
        inkling = by_id["inkling-2-mini-runpod"]
        # RTX PRO 4500 is cheaper ($0.29) but out of stock, so RTX A6000 ($0.31) wins over A40 ($0.45).
        self.assertEqual(inkling["gpu"], "RTX A6000")
        self.assertAlmostEqual(inkling["cost_rate"], 0.31)
        # Wildcard gpu="*" in best.toml keeps Recommended even after dynamic GPU swap.
        self.assertTrue(inkling["best"])

        targets = self.catalog.targets_for("inkling-2-mini-runpod", provider="runpod", live_pricing_by_provider=live_pricing)
        self.assertEqual(targets[0]["gpu"], "RTX A6000")
        self.assertEqual(targets[1]["gpu"], "A40")
        self.assertEqual(targets[-1]["gpu"], "RTX PRO 4500")

    def test_best_wildcard_applies_when_exact_gpu_class_omits_kind(self) -> None:
        # RTX 4090 class defines recipes & images, but omits music; wildcard gpu="*" names ace-step-1.5-turbo-runpod.
        self.assertTrue(self.catalog.is_best("ace-step-1.5-turbo-runpod", "runpod", "RTX 4090"))
        self.assertFalse(self.catalog.is_best("flux1-dev-runpod", "runpod", "RTX 4090"))

    def test_new_omarchy_recipes_z_image_and_minimax_video_loaded(self) -> None:
        for rid in (
            "z-image-turbo-colab",
            "z-image-turbo-runpod",
            "minimax-h3-colab",
            "minimax-h3-runpod",
        ):
            self.assertIn(rid, self.catalog.recipes)
        entries = self.catalog.list_entries({"colab": (True, ""), "runpod": (True, "")})
        by_id = {e["id"]: e for e in entries}
        self.assertEqual(by_id["z-image-turbo-runpod"]["kind"], "image")
        self.assertEqual(by_id["z-image-turbo-runpod"]["vendor"], "alibaba")
        self.assertEqual(by_id["minimax-h3-runpod"]["kind"], "video")
        self.assertEqual(by_id["minimax-h3-runpod"]["vendor"], "minimax")
        self.assertEqual(by_id["minimax-h3-runpod"]["max_seconds"], 5)
        self.assertTrue(by_id["minimax-h3-runpod"]["best"])
        self.assertTrue(by_id["minimax-h3-colab"]["best"])


if __name__ == "__main__":
    unittest.main()
