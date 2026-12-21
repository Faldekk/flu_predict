"""Spójność modeli, Auto i niezmiennych wydań prognoz."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epidemiologia.experiments import (
    combine_dashboard_auto,
    forecast_dashboard_models,
    evaluate_prospective,
)
from synthetic import synthetic_panel


class FutureForecastTests(unittest.TestCase):
    def test_auto_reuses_selected_model_rows_and_rejects_future_selection(self):
        origin = pd.Timestamp("2025-01-06")
        rows = pd.DataFrame(
            [
                dict(model=m, disease="Grypa", region=r, horizon=h, prediction=v)
                for m, v in (("ridge", 11.0), ("hgb", 22.0))
                for r in ("ŁÓDZKIE", "POMORSKIE")
                for h in (1, 2)
            ]
        )
        choices = dict(
            schema_version=2,
            last_target_date="2025-01-01",
            choices=[
                dict(disease="Grypa", horizon=1, model="ridge"),
                dict(disease="Grypa", horizon=2, model="hgb"),
            ],
        )
        auto = combine_dashboard_auto(rows, choices, origin)
        self.assertEqual(len(auto), 4)
        self.assertTrue(auto.model.eq("auto").all())
        self.assertTrue(auto.loc[auto.horizon.eq(1), "prediction"].eq(11).all())
        self.assertTrue(auto.loc[auto.horizon.eq(2), "selected_model"].eq("hgb").all())
        with self.assertRaises(ValueError):
            combine_dashboard_auto(
                rows, dict(choices, last_target_date="2025-01-13"), origin
            )
        with self.assertRaises(ValueError):
            combine_dashboard_auto(rows[rows.model.eq("ridge")], choices, origin)

    def test_dashboard_updates_auto_and_freezes_all_models_without_overwriting_issue(
        self,
    ):
        data = synthetic_panel(10)
        origin = data.date.max()

        def fake(data, name, **kwargs):
            return pd.DataFrame(
                [
                    dict(
                        model=name,
                        disease=d,
                        region=r,
                        origin=origin,
                        target_date=origin + pd.Timedelta(weeks=h),
                        horizon=h,
                        prediction=10.0,
                    )
                    for d, r in data[["disease", "region"]]
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                    for h in range(1, 9)
                ]
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with (
                patch("epidemiologia.experiments.forecast_v2", side_effect=fake),
                patch("builtins.print"),
            ):
                rows = forecast_dashboard_models(data, output)
                snapshot = next((output / "prospective").glob("*.csv"))
                before = snapshot.with_suffix(".json").read_bytes()
                forecast_dashboard_models(data, output)
            auto = pd.read_csv(output / "forecast.csv")
            self.assertEqual(len(rows), len(auto) * 5)
            self.assertTrue(auto.model.eq("auto").all())
            self.assertTrue(auto.selected_model.eq("persistence").all())
            self.assertEqual(before, snapshot.with_suffix(".json").read_bytes())
            metadata = json.loads(before)
            self.assertEqual(
                hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                metadata["configuration"]["forecast_sha256"],
            )
            self.assertEqual(
                set(pd.read_csv(snapshot).model),
                {"auto", "persistence", "seasonal", "ridge", "hgb", "lightgbm"},
            )

    def test_prospective_excludes_targets_known_on_issue_date(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            folder = output / "prospective"
            folder.mkdir()
            rows = pd.DataFrame(
                [
                    dict(
                        model="ridge",
                        disease="Grypa",
                        region="ŁÓDZKIE",
                        origin="2025-01-06",
                        target_date=t,
                        horizon=h,
                        prediction=10.0,
                    )
                    for t, h in (("2025-01-13", 1), ("2025-01-20", 2))
                ]
            )
            content = rows.to_csv(index=False).encode()
            (folder / "issue.csv").write_bytes(content)
            (folder / "issue.json").write_text(
                json.dumps(
                    dict(
                        created_utc="2025-01-13T10:00:00+00:00",
                        configuration=dict(
                            forecast_sha256=hashlib.sha256(content).hexdigest()
                        ),
                    )
                )
            )
            data = pd.DataFrame(
                [
                    dict(
                        disease="Grypa",
                        region="ŁÓDZKIE",
                        date=pd.Timestamp(t),
                        incidence=12.0,
                    )
                    for t in ("2025-01-13", "2025-01-20")
                ]
            )
            with patch("builtins.print"):
                scores = evaluate_prospective(data, output)
            self.assertEqual(scores.samples.sum(), 1)
            self.assertEqual(scores.horizon.iloc[0], 2)
            self.assertEqual(scores.MAE.iloc[0], 2.0)
