"""Kontrakt danych frontendu oraz samowystarczalność raportu offline."""

from html.parser import HTMLParser
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epidemiologia.dashboard import dashboard
from synthetic import synthetic_panel


class DashboardParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.remote_scripts = []
        self.json_parts = []
        self.in_data = False

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "script":
            self.in_data = attrs.get("id") == "epidemic-data"
            if "src" in attrs:
                self.remote_scripts.append(attrs["src"])

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_data = False

    def handle_data(self, value):
        if self.in_data:
            self.json_parts.append(value)


class DashboardTests(unittest.TestCase):
    def build(self, data, directory):
        with patch("builtins.print"):
            path = dashboard(data, directory)
        html = path.read_text(encoding="utf-8")
        parsed = DashboardParser()
        parsed.feed(html)
        return html, parsed, json.loads("".join(parsed.json_parts))

    def test_complete_component_contract_without_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            data = synthetic_panel(10)
            before = data.copy(deep=True)
            html, parsed, payload = self.build(data, directory)
            expected = {
                "disease",
                "region",
                "model",
                "horizon",
                "mae",
                "bias",
                "coverage",
                "intervalCount",
                "latest",
                "level",
                "chart",
                "ranking",
                "intervals",
                "export",
                "sidebar",
                "menu-toggle",
                "source-date",
                "weekly-change",
                "forecast-peak",
                "forecast-peak-date",
                "chart-caption",
                "active-filters",
                "live-status",
            }
            self.assertTrue(expected.issubset(parsed.ids))
            self.assertEqual(len(parsed.ids), len(set(parsed.ids)))
            self.assertFalse(parsed.remote_scripts)
            self.assertNotIn("__EPIDEMIC_SCRIPT__", html)
            self.assertNotIn("__EPIDEMIC_DATA__", html)
            self.assertEqual(payload["forecast"], [])
            self.assertEqual(payload["metadata"]["source"], "Centrum e-Zdrowia")
            pd.testing.assert_frame_equal(data, before)

    def test_compact_payload_preserves_values_and_vintages(self):
        with tempfile.TemporaryDirectory() as directory:
            data = synthetic_panel(10)
            row = {
                "model": "ridge",
                "disease": "Grypa",
                "region": "ŁÓDZKIE",
                "origin": "2024-01-01",
                "target_date": "2024-01-08",
                "horizon": 1,
                "target": 12.125,
                "prediction": 10.5,
                "lower90": 8.0,
                "upper90": 14.0,
                "unused_feature": "internal",
            }
            pd.DataFrame([row]).to_csv(
                Path(directory, "study_predictions.csv"), index=False
            )
            html, parsed, payload = self.build(data, directory)
            self.assertEqual(payload["predictions"][0]["prediction"], 10.5)
            self.assertNotIn("unused_feature", payload["predictions"][0])
            self.assertEqual(payload["benchmark_history"][0]["incidence"], 12.125)
            self.assertEqual(payload["benchmark_history"][0]["date"], "2024-01-08")
            self.assertNotEqual(payload["history"][0]["incidence"], 12.125)

    def test_embedded_json_cannot_close_script(self):
        with tempfile.TemporaryDirectory() as directory:
            data = synthetic_panel(2)
            malicious = "</script><script>alert(1)</script>"
            data.loc[0, "region"] = malicious
            html, parsed, payload = self.build(data, directory)
            self.assertNotIn(malicious, html)
            self.assertEqual(payload["history"][0]["region"], malicious)
