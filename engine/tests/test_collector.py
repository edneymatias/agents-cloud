import os
import tempfile
import unittest
from unittest import mock

from engine.collector_colab import collect_record
from engine.providers.base import UsageSnapshot


class _FakeDriver:
    def __init__(self, snap: UsageSnapshot) -> None:
        self._snap = snap

    def usage(self) -> UsageSnapshot:
        return self._snap


class TestColabCollector(unittest.TestCase):
    def test_live_balance_and_stale_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "XDG_CACHE_HOME": os.path.join(tmp, "cache"),
                "XDG_CONFIG_HOME": os.path.join(tmp, "config"),
                "XDG_STATE_HOME": os.path.join(tmp, "state"),
                "PI_CODING_AGENT_DIR": os.path.join(tmp, "pi-empty"),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                live = _FakeDriver(
                    UsageSnapshot(
                        provider="colab",
                        authenticated=True,
                        remaining=184.5,
                        total=200.0,
                        burn_rate_per_hour=10.05,
                        unit="CU",
                    )
                )
                rec = collect_record(force=True, driver=live)
                self.assertTrue(rec["ready"])
                self.assertEqual(rec["id"], "colab")
                self.assertEqual(rec["balance"]["remaining"], 184.5)
                self.assertEqual(rec["balance"]["funded"], 200.0)
                self.assertEqual(rec["balance"]["currency"], "CU")
                self.assertFalse(rec["limitsStale"])

                failing = _FakeDriver(
                    UsageSnapshot(
                        provider="colab",
                        authenticated=True,
                        error="network timeout",
                    )
                )
                stale_rec = collect_record(force=True, driver=failing)
                self.assertTrue(stale_rec["limitsStale"])
                self.assertEqual(stale_rec["balance"]["remaining"], 184.5)


if __name__ == "__main__":
    unittest.main()
