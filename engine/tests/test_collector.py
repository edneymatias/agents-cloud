"""Zero-mock tests for Colab balance collector using a real ColabDriver and real executable CLI stub."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from engine.collector_colab import collect_record
from engine.providers.colab import ColabDriver
from engine.tests.helpers import ScopedEnv, write_executable, xdg_env


class TestColabCollector(unittest.TestCase):
    def test_live_balance_and_stale_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live_cli = write_executable(
                root / "colab_live",
                "#!/usr/bin/env bash\n"
                'if [ "$1" = "usage" ]; then\n'
                '  echo "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)"\n'
                '  echo "Current balance: 184.50 compute units"\n'
                '  echo "Total: 200.00 CU"\n'
                '  echo "Usage rate: 10.05 CU/hr"\n'
                "  exit 0\n"
                "fi\n"
                'if [ "$1" = "sessions" ]; then\n'
                '  echo "[colab] No active sessions found on server."\n'
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
            )
            failing_cli = write_executable(
                root / "colab_fail",
                "#!/usr/bin/env bash\necho 'network timeout' >&2\nexit 1\n",
            )
            with ScopedEnv(xdg_env(root)):
                live_drv = ColabDriver(cli_bin=str(live_cli))
                rec = collect_record(force=True, driver=live_drv)
                self.assertTrue(rec["ready"])
                self.assertEqual(rec["id"], "colab")
                self.assertEqual(rec["balance"]["remaining"], 184.5)
                self.assertEqual(rec["balance"]["funded"], 200.0)
                self.assertEqual(rec["balance"]["currency"], "CU")
                self.assertFalse(rec["limitsStale"])

                failing_drv = ColabDriver(cli_bin=str(failing_cli))
                stale_rec = collect_record(force=True, driver=failing_drv)
                self.assertTrue(stale_rec["limitsStale"])
                self.assertEqual(stale_rec["balance"]["remaining"], 184.5)


if __name__ == "__main__":
    unittest.main()
