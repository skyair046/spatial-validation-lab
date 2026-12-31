import csv
import math
from pathlib import Path
import unittest

from .holdout import DAYS, GRID, Series, evaluate, pooled, predict, synthetic
from .snow import Parameters, simulate


class TimeSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic()
        cls.small = (Parameters(0., 2.), Parameters(.5, 3.), Parameters(-1., 1.))
        cls.scores, cls.daily, cls.cases = evaluate(cls.data, cls.small)

    def test_every_future_day_scored_exactly_once(self):
        self.assertEqual([(r["training_days"], r["test_days"]) for r in self.scores],
                         [(n * DAYS, DAYS) for n in range(2, 6)])
        self.assertEqual([(r["season"], r["day"]) for r in self.daily],
                         [(s, d) for s in range(3, 7) for d in range(1, DAYS + 1)])
        self.assertEqual(len(GRID), 975)

    def test_future_label_perturbation(self):
        # Repeat experiment 01's idea on the time axis. Rerun the entire first fit.
        x = self.data.before(3 * DAYS)
        offset = 2 * DAYS
        z = Series(x.precip, x.temp, x.target[:offset] + tuple(v + 100 for v in x.target[offset:]))
        scores, rows, cases = evaluate(x)
        changed_scores, changed_rows, changed_cases = evaluate(z)
        self.assertEqual(cases, changed_cases)
        for field in ("hbv_mm", "calendar_mm"):
            self.assertEqual([r[field] for r in rows], [r[field] for r in changed_rows])
        self.assertNotEqual(scores[0]["hbv_rmse_mm"], changed_scores[0]["hbv_rmse_mm"])

    def test_past_only_calendar_baseline(self):
        for row in self.daily:
            start = row["day"] - 1
            end = (row["season"] - 1) * DAYS
            expected = sum(self.data.target[start:end:DAYS]) / (row["season"] - 1)
            self.assertAlmostEqual(row["calendar_mm"], expected, places=10)

    def test_contiguous_replay(self):
        for k, (p, t, par) in enumerate(self.cases):
            full = simulate(p, t, par)
            selected = self.daily[k * DAYS:(k + 1) * DAYS]
            self.assertEqual([s.solid for s in full[-DAYS:]], [r["hbv_mm"] for r in selected])

    def test_nonempty_pack_crosses_the_boundary(self):
        # Summer melt clears all stores in the demo; exercise a nonzero transition, too.
        past = Series((0.,) * (DAYS-1) + (10.,), (-2.,) * DAYS, (0.,) * DAYS)
        _, _, _, future = predict(past, [0.] * DAYS, [1.] * DAYS, (Parameters(),))
        self.assertEqual(future[0].solid, 8.)
        self.assertAlmostEqual(future[0].liquid, .8)

    def test_reference_tables(self):
        folder = Path(__file__).resolve().parents[1] / "docs" / "temporal"
        with (folder / "daily.csv").open(encoding="utf8") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        with (folder / "scores.csv").open(encoding="utf8") as f:
            scores = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1460)
        self.assertEqual(len(scores), 4)
        for i, summary in enumerate(scores):
            for key, col in zip(("hbv_rmse_mm", "calendar_rmse_mm"), pooled(rows[i*DAYS:(i+1)*DAYS])):
                self.assertAlmostEqual(col, float(summary[key]), places=7)
        for key, actual in zip(("hbv_rmse_mm", "calendar_rmse_mm"), pooled(rows)):
            expected = math.sqrt(sum(float(r[key])**2 for r in scores) / len(scores))
            self.assertAlmostEqual(actual, expected, places=7)

    def test_reject_incomplete_seasons_and_short_history(self):
        with self.assertRaises(ValueError):
            self.data.before(29)
        with self.assertRaises(ValueError):
            evaluate(self.data.before(2 * DAYS))
        with self.assertRaises(ValueError):
            Series((1.,) * DAYS, (1.,) * DAYS, (float("nan"),) * DAYS)


if __name__ == "__main__":
    unittest.main()
