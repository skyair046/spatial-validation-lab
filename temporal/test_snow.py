import unittest

from .check import DOCS, TOL, compare, event, numeric_output, samples, validate_stores
from .snow import Day, Parameters, simulate


class SnowChecks(unittest.TestCase):
    def test_reference_event(self):
        compare([event()], numeric_output(DOCS / "octave-event.csv"))

    def test_melt_without_outflow(self):
        run = simulate(*event())
        self.assertEqual(run[2], Day(23, 2, 0, 2, 0))
        self.assertEqual(run[3], Day(23.5, 1.5, 0, 0, .5))

    def test_threshold_is_rain(self):
        self.assertEqual(simulate([4], [0], Parameters(sfcf=1.2))[0], Day(0, 0, 4, 0, 0))

    def test_snow_correction_and_retention(self):
        result = simulate([10, 4], [-1, 0], Parameters(sfcf=1.2))
        self.assertEqual(result[0].solid, 12)
        self.assertAlmostEqual(result[1].release, 2.8)

    def test_no_melt_beyond_available_snow(self):
        self.assertEqual(simulate([1], [8], initial=(2, .1))[0], Day(0, 0, 3.1, 2, 0))

    def test_freeze_limited_to_liquid(self):
        self.assertEqual(simulate([0], [-20], initial=(6, .25))[0], Day(6.25, 0, 0, 0, .25))

    def test_continuation_preserves_state(self):
        p, t, par = event()
        first = simulate(p[:5], t[:5], par)
        second = simulate(p[5:], t[5:], par, initial=first[-1][:2])
        self.assertEqual(first + second, simulate(p, t, par))

    def test_mass_closure(self):
        for p, t, par in samples():
            self.assertLessEqual(validate_stores(p, t, par, simulate(p, t, par)), TOL)

    def test_misaligned_and_missing_values(self):
        for p, t in [([0, 1], [0]), ([], []), ([-1], [2]), ([1], [float("nan")])]:
            with self.assertRaises(ValueError):
                simulate(p, t)

    def test_bad_reference_fails(self):
        ref = numeric_output(DOCS / "octave-event.csv")
        for bad in [ref[1:], ref + ref[:1], [(0, 1, Day(0, 0, 0, 0, 0))] + ref[1:]]:
            with self.assertRaises(ValueError):
                compare([event()], bad)


if __name__ == "__main__":
    unittest.main()
