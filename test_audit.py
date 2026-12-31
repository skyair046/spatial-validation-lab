"""Small numerical counterexamples and regression checks for the demo."""

from itertools import product
import unittest

import numpy as np

from audit import WIDTHS, example, sweep
from leakage import audit, changed_targets, distance_target, split


def direct_distances(labels, cap):
    """Independent oracle for small complete rasters. No distance transform."""
    result = np.zeros(labels.shape)
    for cell in np.ndindex(labels.shape):
        opposite = np.argwhere(labels != labels[cell])
        distance = np.linalg.norm(opposite - cell, axis=1).min()
        result[cell] = min(cap, distance) * (-1 if labels[cell] else 1)
    return result


class SpatialAuditTests(unittest.TestCase):
    def setUp(self):
        self.labels, self.test = example()

    def test_fixed_denominator_before_quality_filter(self):
        result = audit(self.labels, self.test)
        self.assertEqual(result.counts(), {
            "train": 13684, "full_changed": 3631, "masked_changed": 0,
            "reliable": 8872, "excluded": 4812,
        })
        self.assertFalse((result.full_changed & result.reliable).any())
        self.assertFalse((result.train & result.test).any())

    def test_two_different_questions(self):
        result = audit(self.labels, self.test, flip="all")
        self.assertEqual(result.full_changed.sum(), 4812)
        self.assertFalse(result.masked_changed.any())
        no_buffer = audit(self.labels, self.test, buffer=0, flip="buffer")
        self.assertFalse(no_buffer.full_changed.any())

    def test_one_pixel_trace(self):
        cell = (15, 76)
        support = split(self.test, 4)
        self.assertTrue(support[cell])
        for mask, expected in [(np.ones_like(support), (-20, -5)), (support, (-20, -20))]:
            values = tuple(distance_target(y, mask)[cell]
                           for y in (self.labels, self.labels ^ self.test))
            self.assertEqual(values, expected)
        self.assertFalse(audit(self.labels, self.test).reliable[cell])

    def test_distances_match_enumeration_and_reliability_is_exact(self):
        # Enumerate all eight possible assignments of the three hidden cells.
        labels = np.array([[0, 0, 0, 0, 0],
                           [0, 0, 0, 1, 1],
                           [0, 0, 1, 1, 1]], dtype=bool)
        hidden = np.zeros_like(labels)
        hidden[:, 2] = True
        for cap in (1, 1.5, 4):
            with self.subTest(cap=cap):
                result = audit(labels, hidden, buffer=0, cap=cap)
                masked = distance_target(labels, ~hidden, cap)
                self.assertTrue(np.isnan(masked[hidden]).all())
                self.assertTrue(np.isfinite(masked[~hidden]).all())
                invariant = ~hidden
                for bits in product((False, True), repeat=int(hidden.sum())):
                    variant = labels.copy()
                    variant[hidden] = bits
                    truth = direct_distances(variant, cap)
                    np.testing.assert_allclose(
                        truth, distance_target(variant, np.ones_like(variant), cap)
                    )
                    invariant &= np.isclose(truth, masked)
                np.testing.assert_array_equal(result.reliable, invariant)

    def test_all_scenarios_and_reach(self):
        rows = list(sweep(self.labels, self.test, WIDTHS, 20))
        self.assertEqual(len(rows), 21)
        for row in rows:
            self.assertEqual(row["masked_changed"], 0)
            self.assertEqual(row["train"], row["reliable"] + row["excluded"])
        self.assertEqual(audit(self.labels, self.test, buffer=20).full_changed.sum(), 0)
        wide = audit(self.labels, self.test, buffer=20, flip="all")
        self.assertGreater(wide.full_changed.sum(), 0)
        self.assertEqual(audit(self.labels, self.test, cap=4).full_changed.sum(), 0)

    def test_uint8_uses_boolean_not_bitwise_flip(self):
        original = audit(self.labels, self.test)
        unsigned = audit(self.labels.astype("uint8"), self.test.astype("uint8"))
        for key in vars(original):
            np.testing.assert_array_equal(getattr(unsigned, key), getattr(original, key))

    def test_custom_builder_detects_nan_transitions(self):
        y = np.array([[1, 0, 1, 0]])
        train = np.array([[True, True, False, True]])

        def builder(labels, support):
            return np.array([[1, np.nan if labels[0, 2] else 1, 0, np.nan]])

        changed = changed_targets(builder, y, train, ~train)
        np.testing.assert_array_equal(changed, [[False, True, False, False]])

    def test_no_train_label_may_be_flipped(self):
        with self.assertRaises(ValueError):
            changed_targets(lambda y, t: y, self.labels, ~self.test, ~self.test)

    def test_bad_inputs_fail_loudly(self):
        for kwargs in ({"buffer": -1}, {"cap": 0}, {"cap": np.nan},
                       {"buffer": 999}, {"flip": "typo"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                audit(self.labels, self.test, **kwargs)
        for bad in (np.zeros_like(self.labels), self.labels[:2], self.labels + 2,
                    np.ma.array(self.labels, mask=self.test)):
            with self.assertRaises(ValueError):
                audit(bad, self.test)
        with self.assertRaises(ValueError):
            audit(self.labels, np.zeros_like(self.test))


if __name__ == "__main__":
    unittest.main()
