import unittest

import numpy as np
from PIL import Image

from chartqa_budget.metrics import exact_pair, exact_score, extract_features
from chartqa_budget.phase4 import bootstrap_mean, route


class MetricTests(unittest.TestCase):
    def test_format_normalization_preserves_numeric_meaning(self):
        for label, prediction in [
            ("Blue", " blue "),
            ("100", "100.0"),
            ("8579", "8 579"),
            ("1234567", "1,234,567"),
            ("50%", "50.0%"),
            ("−2", "-2"),
        ]:
            with self.subTest(label=label, prediction=prediction):
                self.assertTrue(exact_pair(label, prediction))

    def test_rejects_tolerance_unit_changes_and_invalid_answers(self):
        for label, prediction in [
            ("2019", "2017"),
            ("100", "104"),
            ("12", "1 2"),
            ("50", "50%"),
            ("0.15", "15%"),
            ("nan", "nan"),
            ("", ""),
            ("inf", "inf"),
        ]:
            with self.subTest(label=label, prediction=prediction):
                self.assertFalse(exact_pair(label, prediction))

    def test_multiple_references(self):
        self.assertEqual(exact_score(["blue", "navy"], "NAVY"), 1)
        self.assertEqual(exact_score(["blue", "navy"], "red"), 0)

    def test_features_and_threshold_boundary(self):
        image = Image.new("RGB", (40, 20), "white")
        features = extract_features(image, "How many bars?")
        self.assertEqual(features.shape, (16,))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features[3], 1)
        self.assertEqual(features[10], 2)
        self.assertEqual(features[11], 0)
        model = {
            "columns": np.array([0]),
            "mean": np.array([0]),
            "scale": np.array([1]),
            "coef": np.array([0]),
            "intercept": np.array(0),
            "threshold": np.array(0),
        }
        self.assertEqual(route(model, image, "How many bars?"), 256)
        model["intercept"] = np.array(1)
        self.assertEqual(route(model, image, "How many bars?"), 512)

    def test_bootstrap_degenerate_difference_and_minimum_cohort(self):
        self.assertEqual(
            bootstrap_mean([0, 0, 0], repeats=30), {"estimate": 0, "ci_low": 0, "ci_high": 0}
        )
        with self.assertRaises(ValueError):
            bootstrap_mean([1])


if __name__ == "__main__":
    unittest.main()
