from __future__ import annotations

import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_grade(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ROOT / "grade"), *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


class GraderCliTests(unittest.TestCase):
    def test_scan_finds_all_modules(self) -> None:
        result = run_grade("scan")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Found 14 modules", result.stdout)
        self.assertIn("09-inference-serving-optimization", result.stdout)

    def test_doctor_passes_for_local_grading_without_key(self) -> None:
        result = run_grade("doctor")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Doctor checks passed for local grading", result.stdout)

    def test_passing_fixture_scores_five(self) -> None:
        result = run_grade("06", "--submission", "tests/fixtures/passing-module-06")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Local evidence score: 5/5", result.stdout)

    def test_sparse_fixture_scores_below_passing_threshold(self) -> None:
        result = run_grade("06", "--submission", "tests/fixtures/sparse-module-06")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("Local evidence score: 2/5", result.stdout)

    def test_comments_without_ai_falls_back_to_local_mode(self) -> None:
        result = run_grade(
            "06",
            "--submission",
            "tests/fixtures/passing-module-06",
            "--comments",
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Inline comments require --ai", result.stdout)


if __name__ == "__main__":
    unittest.main()
