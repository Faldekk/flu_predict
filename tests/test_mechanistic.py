"""Niezmienniki równań i obserwacji, niezależne od skuteczności prognoz."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epidemiologia.models.compartmental import Biology, simulate, CompartmentalModel


class MechanisticTests(unittest.TestCase):
    def test_population_and_nonnegative(self):
        for kind in ("sir", "seir", "sirs", "seirs"):
            _, state = simulate(kind, Biology(), 0.3, 0.001, 0, 40)
            np.testing.assert_allclose(state[:4].sum(axis=0), 1, atol=1e-8)
            self.assertGreaterEqual(state[:4].min(), -1e-9)

    def test_zero_beta_means_no_new_infections(self):
        for kind in ("sir", "seir", "sirs", "seirs"):
            cases, _ = simulate(kind, Biology(), 0, 0.001, 0, 8)
            np.testing.assert_array_equal(cases, np.zeros(8))

    def test_no_waning_in_sir(self):
        _, state = simulate("sir", Biology(), 0, 0, 0, 8)
        np.testing.assert_allclose(state[3], 0.4, atol=1e-10)
        _, waning = simulate("sirs", Biology(), 0, 0, 0, 8)
        self.assertLess(waning[3, -1], 0.4)

    def test_observation_is_incidence_integral(self):
        biology = Biology(reporting=0.2)
        cases, state = simulate("seirs", biology, 0.3, 0.001, 0, 8)
        np.testing.assert_allclose(cases.sum(), (state[4, -1] - state[4, 0]) * 20000)
        self.assertFalse(np.allclose(cases, state[2, 1:] * 100000))

    def test_weekly_aggregation_matches_long_run(self):
        biology = Biology()
        full, _ = simulate("seirs", biology, 0.3, 0.001, 0, 2)
        first, state = simulate("seirs", biology, 0.3, 0.001, 0, 1)
        second, _ = simulate("seirs", biology, 0.3, 0.001, 7, 1, state=state[:, -1])
        np.testing.assert_allclose(full, [first[0], second[0]], rtol=1e-6)

    def test_invalid_initial_state(self):
        with self.assertRaises(ValueError):
            simulate("seirs", Biology(), 0.3, 0.8, 0, 8)
        with self.assertRaises(ValueError):
            Biology(reporting=0)

    def test_calibration_reproducible_and_missing_observation(self):
        import pandas as pd

        values, _ = simulate("seirs", Biology(), 0.3, 0.001, 0, 20)
        data = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=20, freq="W-MON"),
                "disease": "Grypa",
                "region": "ŁÓDZKIE",
                "incidence": values,
            }
        )
        data = data.drop(index=5)
        samples = pd.DataFrame(
            {
                "disease": ["Grypa"] * 8,
                "region": ["ŁÓDZKIE"] * 8,
                "origin": data.date.max(),
                "horizon": range(1, 9),
            }
        )
        a = CompartmentalModel().fit(samples, data)
        b = CompartmentalModel().fit(samples, data)
        np.testing.assert_allclose(a.predict(samples), b.predict(samples))
        self.assertTrue(np.isfinite(a.predict(samples)).all())
        self.assertEqual(a.diagnostics[0]["status"], "ok")

    def test_failure_is_visible_not_silent_fallback(self):
        import pandas as pd

        data = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01"]),
                "disease": ["RSV"],
                "region": ["ŁÓDZKIE"],
                "incidence": [1.0],
            }
        )
        samples = pd.DataFrame(
            {
                "disease": ["RSV"],
                "region": ["ŁÓDZKIE"],
                "origin": data.date,
                "horizon": [1],
            }
        )
        model = CompartmentalModel().fit(samples, data)
        self.assertTrue(np.isnan(model.predict(samples)[0]))
        self.assertEqual(model.diagnostics[0]["status"], "failed")
