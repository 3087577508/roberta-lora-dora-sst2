"""Regression tests on the published data. Mutations live only in memory."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from check_results import ROOT, audit_tensors, check, read
from sensitivity import paired_intervals


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.rows = read(ROOT / "dora-8-42/gradients.csv")

    def test_dora_ranks(self):
        self.assertEqual(audit_tensors(self.rows, "dora", 8), [7, 8] * 6)

    def test_swapped_rank_detected(self):
        self.rows[0]["rank"] = "8"
        with self.assertRaisesRegex(ValueError, "Rank"):
            audit_tensors(self.rows, "dora", 8)

    def test_missing_magnitude_detected(self):
        rows = [r for r in self.rows if "magnitude" not in r["name"]]
        with self.assertRaisesRegex(ValueError, "tensor set"):
            audit_tensors(rows, "dora", 8)

    def test_zero_gradient_detected(self):
        self.rows[0]["gradient_norm"] = "0"
        with self.assertRaisesRegex(ValueError, "gradient"):
            audit_tensors(self.rows, "dora", 8)

    def test_prediction_corruption(self):
        def corrupt(path):
            rows = read(path)
            if path.name == "predictions.csv":
                rows[0]["pred"] = str(1-int(rows[0]["pred"]))
            return rows
        with patch("check_results.read", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "Prediction"):
                check()

    def test_incomplete_lock(self):
        source = json.loads((ROOT / "locked.json").read_text())
        config = json.loads((ROOT / "config.json").read_text())
        with patch("check_results.json.loads", side_effect=[config, source[:-1]]):
            with self.assertRaisesRegex(ValueError, "Run count"):
                check()

    def test_resampling_preserves_pairing(self):
        frame = pd.read_csv(ROOT / "examples.csv").query("budget == 8")
        delta = (frame.dora.eq(frame.label).astype(int) - frame.uniform.eq(frame.label).astype(int))
        matrix = delta.to_numpy().reshape(3, 872).T
        samples = np.stack([matrix, -matrix, matrix-matrix], axis=-1)
        lo, hi = paired_intervals(samples, draws=512)
        self.assertAlmostEqual(lo[0], -hi[1])
        self.assertEqual((lo[2], hi[2]), (0, 0))

    def test_depth_share_from_projection_records(self):
        records = pd.read_csv(ROOT / "layer_updates.csv")
        summary = pd.read_csv(ROOT / "depth_by_seed.csv")
        self.assertEqual(len(records), 432)
        self.assertEqual(len(summary), 18)
        for row in summary.itertuples():
            g = records[(records.method == row.method) & (records.budget == row.budget)
                        & (records.seed == row.seed)]
            self.assertEqual(len(g), 24)
            fraction = g.loc[g.layer <= 6, "squared_norm"].sum() / g.squared_norm.sum()
            self.assertAlmostEqual(100*fraction, row.early_share_pct, places=7)

    def test_bootstrap_centers_match_csv(self):
        paired = pd.read_csv(ROOT / "paired_pp.csv")
        intervals = pd.read_csv(ROOT / "sensitivity.csv")
        for budget, name in [(8, "low"), (16, "high")]:
            g = paired[paired.budget == budget]
            estimates = intervals[intervals.contrast_type == name].set_index("comparison")
            for key, group in g.groupby("comparison"):
                result = estimates.loc[key]
                self.assertAlmostEqual(group.accuracy_pp.mean(), result.mean_pp)
                for s in (42,123,2026):
                    mean = group.loc[group.seed != s, "accuracy_pp"].mean()
                    self.assertAlmostEqual(mean, result[f"omit_{s}_pp"])


if __name__ == "__main__":
    unittest.main()
