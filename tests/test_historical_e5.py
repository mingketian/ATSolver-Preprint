"""Offline regression checks for the published E5 reconstruction metrics."""

import ast
import csv
import importlib.util
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[1]
HAS_ANALYSIS_DEPS = all(
    importlib.util.find_spec(name) is not None for name in ("numpy", "pandas")
)


@unittest.skipUnless(HAS_ANALYSIS_DEPS, "E5 analysis requires NumPy and pandas")
class HistoricalE5MetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory(prefix="atsolver-e5-metrics-")
        cls.addClassCleanup(cls.work.cleanup)
        destination = Path(cls.work.name) / "records"
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "tools/prepare_reproduction.py"),
             "--bundle", "historical_e5", "--output-dir", str(destination)],
            check=True, capture_output=True, text=True,
        )
        bundle = destination / "historical_e5"
        completed = subprocess.run(
            [sys.executable, "-B",
             str(ROOT / "shared/analysis/historical/e5/recompute.py"),
             "--bundle", str(bundle)],
            check=True, capture_output=True, text=True,
        )
        cls.lines = completed.stdout.splitlines()
        with (bundle / "data/runs.csv").open(newline="") as stream:
            cls.runs = list(csv.DictReader(stream))
        with (bundle / "data/replay_measurements.csv").open(newline="") as stream:
            cls.replays = list(csv.DictReader(stream))

    def effect(self, name):
        prefix = "EFFECT " + name + " GM "
        line = next(line for line in self.lines if line.startswith(prefix))
        return float(line[len(prefix):].split()[0])

    def independent_deployment_ratio(self, include_verification):
        phases = ["preprocess_time_sec", "setup_time_sec", "solve_time_sec"]
        if include_verification:
            phases.append("verify_time_sec")
        by_task = defaultdict(list)
        for row in self.replays:
            by_task[row["task_id"]].append(sum(float(row[key]) for key in phases))
        paired = defaultdict(dict)
        for row in self.runs:
            values = by_task[row["task_id"]]
            self.assertEqual(len(values), 5)
            paired[(row["matrix_id"], row["repetition"])][row["condition"]] = (
                statistics.median(values)
            )
        by_matrix = defaultdict(list)
        for (matrix, _), values in paired.items():
            by_matrix[matrix].append(
                values["G_knowledge_compatible_probe"] / values["G_knowledge"]
            )
        return math.exp(statistics.mean(
            math.log(statistics.median(values)) for values in by_matrix.values()
        ))

    def test_paper_deployment_sums_each_replay_before_median(self):
        observed = self.effect("median_paper_deployment_time_sec")
        self.assertAlmostEqual(observed, self.independent_deployment_ratio(False), places=12)
        self.assertEqual(format(100 * (1 - observed), ".1f"), "3.8")

    def test_verified_deployment_preserves_archived_definition(self):
        observed = self.effect("median_verified_deployment_time_sec")
        self.assertAlmostEqual(observed, self.independent_deployment_ratio(True), places=12)
        self.assertEqual(format(100 * (1 - observed), ".1f"), "3.7")
        error = next(line for line in self.lines
                     if line.startswith("VERIFIED_DEPLOY_FORMULA_MAXERR "))
        self.assertLess(float(error.split()[1]), 1e-12)

    def test_api_percentage_uses_unrounded_recorded_fees(self):
        fees = defaultdict(float)
        for row in self.runs:
            fees[row["condition"]] += float(row["provider_modeled_cost_usd"])
        expected = 100 * (fees["G_knowledge_compatible_probe"] / fees["G_knowledge"] - 1)
        prefix = "API_COST_CHANGE "
        actual = ast.literal_eval(next(line[len(prefix):] for line in self.lines
                                       if line.startswith(prefix)))
        self.assertAlmostEqual(actual["increase_percent"], expected, places=10)
        self.assertEqual(actual["increase_percent_1dp"], "31.5")


if __name__ == "__main__":
    unittest.main()
