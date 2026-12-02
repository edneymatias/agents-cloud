import unittest
from pathlib import Path

from engine.catalog import load_catalog


class TestCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_catalog(Path(__file__).resolve().parent.parent)

    def test_v1_recipes_loaded(self) -> None:
        self.assertIn("glm-5.3-flash-colab-g4", self.catalog.recipes)
        self.assertIn("qwen3-coder-30b-colab-l4", self.catalog.recipes)
        self.assertIn("flux2-klein-4b-colab", self.catalog.recipes)
        self.assertIn("ace-step-1.5-turbo-colab", self.catalog.recipes)

    def test_eligible_gpu_filtering(self) -> None:
        entries = self.catalog.list_entries(
            {"colab": (True, "")},
            eligible_by_provider={"colab": ["L4", "T4"]},
        )
        by_id = {e["id"]: e for e in entries}
        self.assertFalse(by_id["glm-5.3-flash-colab-g4"]["available"])
        self.assertTrue(by_id["qwen3-coder-30b-colab-l4"]["available"])
        self.assertTrue(by_id["flux2-klein-4b-colab"]["available"])

    def test_v1_runtimes_loaded(self) -> None:
        for rid, recipe in self.catalog.recipes.items():
            rt = recipe["runtime"]
            self.assertIn(rt, self.catalog.runtimes, f"Missing runtime {rt} for {rid}")
            self.assertTrue(self.catalog.runtimes[rt].get("bootstrap_script"))

    def test_best_recommendations(self) -> None:
        self.assertTrue(self.catalog.is_best("glm-5.3-flash-colab-g4", "colab", "G4"))
        self.assertTrue(self.catalog.is_best("qwen-image-20b-colab", "colab", "G4"))
        self.assertTrue(self.catalog.is_best("ace-step-1.5-turbo-colab", "colab", "G4"))

    def test_list_entries_auth_and_measurements(self) -> None:
        entries = self.catalog.list_entries({"colab": (True, "")})
        by_id = {e["id"]: e for e in entries}
        glm = by_id["glm-5.3-flash-colab-g4"]
        self.assertTrue(glm["available"])
        self.assertTrue(glm["best"])
        self.assertEqual(glm["kind"], "text")
        self.assertEqual(glm["cost_rate"], 10.05)
        self.assertAlmostEqual(glm["decode_tok_s"], 102.3, places=1)
        self.assertEqual(glm["context"], 131072)

        unauthed = self.catalog.list_entries({"colab": (False, "Sign in first")})
        self.assertTrue(all(not e["available"] for e in unauthed))


if __name__ == "__main__":
    unittest.main()
