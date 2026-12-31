"""Fast checks of the two validation designs; full reference runs are separate."""

import csv
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss

from benchmark import (
    FOLDS, INPUTS, LAYOUTS, PROTOCOLS, SIDE, design, distance_breakdown,
    evaluate_scene, fold_indices, make_scene, metrics, nearest_distance, paired, predict_oof,
)


class ValidationDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_scene(0)
        cls.rows, cls.maps = evaluate_scene(0, trees=3)

    def test_repeatable_scene_and_distinct_seeds(self):
        copy = make_scene(0)
        for field in vars(copy):
            np.testing.assert_array_equal(getattr(copy, field), getattr(self.scene, field))
        self.assertFalse(np.array_equal(copy.labels, make_scene(1).labels))
        self.assertEqual(copy.signals.shape, (2916, 3))

    def test_disjoint_equal_folds_cover_all_cells_once(self):
        for layout in LAYOUTS:
            xy, groups = design(self.scene, layout)
            for name, folds in groups.items():
                seen = np.zeros(len(xy), dtype=int)
                for k, tr, te in fold_indices(folds):
                    self.assertEqual((len(tr), len(te)), (2592, 324))
                    self.assertEqual(np.intersect1d(tr, te).size, 0)
                    seen[te] += 1
                    if name == "block":
                        np.testing.assert_array_equal(np.ptp(xy[te], axis=0), [17, 17])
                        self.assertTrue(np.all(xy[te] // 18 == [k % 3, k // 3]))
                np.testing.assert_array_equal(seen, np.ones_like(seen))

    def test_shuffle_is_a_paired_control(self):
        xy, a = design(self.scene, "spatial")
        shuffled, b = design(self.scene, "permuted")
        self.assertFalse(np.array_equal(xy, shuffled))
        np.testing.assert_array_equal(np.sort(shuffled @ [1, SIDE]), np.arange(SIDE**2))
        np.testing.assert_array_equal(a["random"], b["random"])
        np.testing.assert_array_equal(self.maps["spatial", "random", "signals"][2],
                                      self.maps["permuted", "random", "signals"][2])

    def test_flipping_held_out_labels_cannot_affect_their_own_predictions(self):
        # Only this fold is invariant. The other folds train on these labels.
        X = np.column_stack((self.scene.signals, self.scene.xy))
        for protocol in PROTOCOLS:
            groups, _, expected = self.maps["spatial", protocol, "signals+xy"]
            mask = groups == 4
            altered = self.scene.labels.copy()
            altered[mask] = 1 - altered[mask]
            p = predict_oof(X, altered, groups, seed=0, trees=3)
            np.testing.assert_array_equal(p[mask], expected[mask])

    def test_distance_uses_the_matching_training_fold(self):
        xy, folds = design(self.scene, "spatial")
        for groups in folds.values():
            d = nearest_distance(xy, groups)
            for i in (0, 15, 17 * SIDE + 17, 27 * SIDE + 26, SIDE ** 2 - 1):
                train_xy = xy[groups != groups[i]]
                self.assertAlmostEqual(d[i], np.linalg.norm(train_xy - xy[i], axis=1).min())
        self.assertEqual(nearest_distance(xy, folds["block"]).max(), 18)

    def test_metrics_and_tie_policy(self):
        y = np.array([0, 0, 0, 1])
        scores = metrics(y, np.array([.1, .5, .3, .8]))
        self.assertAlmostEqual(scores["accuracy"], .75)
        self.assertAlmostEqual(scores["balanced_accuracy"], 5 / 6)
        self.assertAlmostEqual(scores["brier"], .0975)
        self.assertEqual(scores["fp"], 1)

    def test_bin_counts_recover_total_errors(self):
        binned = list(distance_breakdown(0, self.maps))
        self.assertEqual(len(self.rows), 8)
        for r in self.rows:
            bins = [b for b in binned if (b["layout"], b["inputs"]) == (r["layout"], r["inputs"])]
            self.assertEqual([b["cells"] for b in bins], [416, 1056, 960, 484])
            self.assertEqual(sum(b[r["split"] + "_errors"] for b in bins), r["fp"] + r["fn"])

    def test_invalid_folds_and_one_class_are_rejected(self):
        with self.assertRaises(ValueError):
            list(fold_indices(np.zeros(18)))
        folds = np.repeat(np.arange(FOLDS), 2)
        folds[0] = 1
        with self.assertRaises(ValueError):
            list(fold_indices(folds))
        with self.assertRaises(ValueError):
            predict_oof(self.scene.signals, np.zeros_like(self.scene.labels),
                        self.scene.random_fold, seed=0, trees=2)


class ReferenceExample(unittest.TestCase):
    """Recompute the reference scores without fitting another forest."""

    def test_numeric_seed_order_survives_csv(self):
        rows = [dict(seed=str(s), split=split, layout="spatial", inputs="signals",
                     value=str(s)) for s in (10, 2, 1) for split in PROTOCOLS]
        a = paired(rows, "spatial", "signals", "value")
        np.testing.assert_array_equal(a[:, 0], [1, 2, 10])

    def test_reference_rows_from_saved_predictions(self):
        folder = Path(__file__).resolve().parent / "docs" / "benchmark"

        def read(name):
            with (folder / name).open(encoding="utf-8") as f:
                return list(csv.DictReader(f))

        scores = read("scores.csv")
        cells = read("seed0.csv")
        self.assertEqual(len(scores), 12 * 2 * 2 * 2)
        for layout in LAYOUTS:
            matched = [c for c in cells if c["layout"] == layout]
            self.assertEqual(len(matched), SIDE ** 2)
            y = np.array([int(c["label"]) for c in matched])
            for inputs in INPUTS:
                matrix = paired(scores, layout, inputs)
                self.assertEqual(matrix.shape, (12, 2))
                for j, protocol in enumerate(PROTOCOLS):
                    key = protocol + ("_p_xy" if inputs == "signals+xy" else "_p_signals")
                    p = np.array([float(c[key]) for c in matched])
                    ref = next(r for r in scores if r["seed"] == "0" and r["layout"] == layout
                               and r["inputs"] == inputs and r["split"] == protocol)
                    self.assertAlmostEqual(balanced_accuracy_score(y, p >= .5), matrix[0, j])
                    self.assertAlmostEqual(accuracy_score(y, p >= .5), float(ref["accuracy"]))
                    self.assertAlmostEqual(brier_score_loss(y, p), float(ref["brier"]))
