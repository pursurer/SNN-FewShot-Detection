import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPIKEYOLO_ROOT = PROJECT_ROOT / "third_party" / "SpikeYOLO"

for path in (PROJECT_ROOT, SPIKEYOLO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ultralytics.utils.metrics import compute_ap


class SpikeYoloMetricsNumpyCompatTests(unittest.TestCase):
    def test_compute_ap_supports_numpy_2_without_trapz(self):
        recall = np.array([0.0, 0.5, 1.0], dtype=float)
        precision = np.array([1.0, 0.75, 0.5], dtype=float)

        ap, mpre, mrec = compute_ap(recall, precision)

        self.assertGreaterEqual(ap, 0.0)
        self.assertLessEqual(ap, 1.0)
        self.assertEqual(len(mpre), len(mrec))


if __name__ == "__main__":
    unittest.main()
