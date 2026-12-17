"""Regression checks for the entropy extensions. Run with unittest discovery."""
import unittest

import numpy as np

from lung_tda import entropy_profiles as ep
from lung_tda.paper_features import entropy


class EntropyProfiles(unittest.TestCase):
    def test_matches_direct_shannon_entropy_in_every_bin(self):
        diagrams = [
            np.array([[0, 8], [0, 12], [1, 12], [255, 255]]) / 255,
            np.array([[15, 16], [16, 17], [16, 255], [60, 255]]) / 255,
        ]
        expected = []
        for width in (1, 4, 16):
            for axis in (0, 1):
                for d in diagrams:
                    levels = np.rint(d[:, axis] * 255).astype(int) // width
                    expected.extend(entropy(d[levels == j]) for j in range(256 // width))
        np.testing.assert_allclose(ep.profile(diagrams), expected, atol=1e-12)
        self.assertEqual(len(expected), 1344)

    def test_empty_diagrams(self):
        empty = np.empty((0, 2))
        self.assertFalse(ep.profile([empty, empty]).any())

    def test_distances_use_only_the_training_scaler(self):
        rng = np.random.default_rng(44)
        p = rng.normal(size=(6, 1344))
        l = rng.normal(size=(6, 512))
        t = rng.normal(size=(6, 30))
        train = ep.matrices(p, l, t)
        labels = np.array([0, 1, 2, 0, 1, 2])
        single = ep.predict(train, ep.matrices(p[:1], l[2:3], t[:1]), labels)
        mixed = ep.predict(train, ep.matrices(p[:2], l[2:4], np.vstack([t[0], t[1] * 1e6])), labels)
        for k in ep.MODELS:
            np.testing.assert_array_equal(single[k][0], mixed[k][0])
            self.assertEqual(single[k].sum(), 1)
        self.assertEqual(single["entropy_profile"].argmax(), 0)

    def test_reject_test_rows_and_duplicate_groups(self):
        r = {"status": "accepted", "split": "development", "pixel_hash": "same", "label": "benign"}
        folds = np.arange(3)
        with self.assertRaisesRegex(ValueError, "Duplicate slice"):
            ep.development([r, r, r], folds, {}, None, None)
        with self.assertRaisesRegex(ValueError, "development folds"):
            ep.development([r, r, dict(r, split="test")], folds, {}, None, None)


if __name__ == "__main__":
    unittest.main()
