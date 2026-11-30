import os, sys, unittest
import _paths
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(_paths.ROOT, "production", "monitoring"))
import monitor


class Monitor(unittest.TestCase):
    def test_psi_zero_for_identical_and_large_for_shift(self):
        self.assertAlmostEqual(monitor.psi([.25] * 4, [.25] * 4), 0.0, places=9)
        self.assertGreater(monitor.psi([.25] * 4, [.7, .1, .1, .1]), 0.25)

    def test_calibration_error_small_when_calibrated_large_when_not(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.05, 0.95, 20000)
        good = pd.DataFrame({"predicted_probability": p, "retry_success": (rng.random(20000) < p).astype(int)})
        bad = pd.DataFrame({"predicted_probability": p, "retry_success": (rng.random(20000) < p * 0.6).astype(int)})
        self.assertLess(monitor.calibration(good)[0], 0.02)
        self.assertGreater(monitor.calibration(bad)[0], 0.1)

    def test_demo_reference_flags_drift_but_not_healthy(self):
        rep = __import__("json").load(open(os.path.join(_paths.ROOT, "production", "monitoring", "demo_report.json")))
        self.assertEqual(rep[0]["status"], "OK")
        self.assertEqual(rep[1]["status"], "ACT")


if __name__ == "__main__":
    unittest.main()
