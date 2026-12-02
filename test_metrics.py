import math
import unittest

import numpy as np
from lab import ece, evaluate
from metrics import conformal_cutoff, selective_metrics


class SelectiveMetricsTests(unittest.TestCase):
    def test_exact_confidence_is_counted_in_calibration_error(self):
        self.assertEqual(ece(np.array([1.0, 0.5]), np.array([False, True])), 0.75)

    def test_empty_sets_and_singletons(self):
        result = evaluate(np.array([[0.8, 0.2], [0.6, 0.4]]), np.array([0, 1]), 0.25)
        self.assertEqual(result["set_coverage"], 0.5)
        self.assertEqual(result["singleton"], {"coverage": 0.5, "selective_risk": 0})

    def test_corrected_conformal_quantile(self):
        self.assertEqual(conformal_cutoff([0.1, 0.2, 0.3, 0.4], 0.4), 0.3)
        self.assertEqual(conformal_cutoff([0.1, 0.2, 0.3, 0.4], 0.1), math.inf)

    def test_no_acceptances_have_undefined_risk(self):
        self.assertEqual(
            selective_metrics([True], [False]),
            {
                "coverage": 0.0,
                "selective_risk": None,
            },
        )

    def test_risk_conditions_on_acceptance(self):
        result = selective_metrics([True, False, False], [True, True, False])
        self.assertEqual(result, {"coverage": 2 / 3, "selective_risk": 0.5})
