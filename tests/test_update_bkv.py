# This file is part of QOBLIB - Quantum Optimization Benchmarking Library
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the best-known-value tools (update_bkv.py and check_bkv_updates.py).

Regression for the portfolio (06) restructure: the readers key every record by the
canonical name (``a050_t10_s01_b020_l1e-02``), but the files in submissions/ and
solutions/ may be spelled ``po_a050_t10_s01_b020_l1e-2``. Both tools used the key as a
filename, so no submission in that spelling was credited, and an improving solution
was copied next to the reference file instead of replacing it.
"""

from __future__ import annotations

import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "misc" / "ci"))

import check_bkv_updates  # noqa: E402
from site_builder import config  # noqa: E402
from update_bkv import compute_records, process_problem  # noqa: E402

PORTFOLIO_DIR = REPO_ROOT / "06-portfolio"

KEY = "a050_t10_s01_b020_l1e-02"
FILE_NAME = "po_a050_t10_s01_b020_l1e-2"
REFERENCE = f"po_a050_t10_s01/{FILE_NAME}.bst.sol"


class BkvTestCase(unittest.TestCase):
    """Runs each test on a small throw-away repository."""

    problem = "06-portfolio"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(config.configure, config.REPO_ROOT, config.LINKS.repo_url, config.LINKS.ref)
        self.root = Path(tmp.name).resolve()
        config.configure(self.root)
        self.problem_dir = self.root / self.problem
        self.solutions_dir = self.problem_dir / "solutions"
        self.solutions_dir.mkdir(parents=True)

    def add_reference(self, rel_path: str, value: int) -> None:
        path = self.solutions_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# reference\nobjective {value}\n", encoding="utf-8")

    def add_submission(self, source: str, name: str, value: int, **columns: str) -> None:
        inst_dir = self.problem_dir / "submissions" / source / name
        inst_dir.mkdir(parents=True)
        (inst_dir / f"{name}_solution.sol").write_text(
            f"# {source}\nobjective {value}\n", encoding="utf-8")
        row = {
            "Problem": name,
            "Date": f"{source[:4]}-{source[4:6]}-{source[6:8]}",
            "Best Objective Value": str(value),
            "Optimality Bound": "N/A",
            "Modeling Approach": "Integer Program",
            "# Feasible Runs": "1",
            **columns,
        }
        with (inst_dir / f"{name}_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    def solution_files(self) -> dict[str, str]:
        """Each file in solutions/ and where it came from (its first line)."""
        return {
            p.relative_to(self.solutions_dir).as_posix():
                p.read_text(encoding="utf-8").splitlines()[0].removeprefix("# ")
            for p in self.solutions_dir.rglob("*.sol")
        }


class TestPortfolioRecords(BkvTestCase):
    def test_submission_is_credited_in_either_spelling(self):
        self.add_reference(REFERENCE, -100)
        for source, name, value in (("20260101_A_B", FILE_NAME, -110),
                                    ("20260102_C_D", KEY, -120)):
            with self.subTest(name=name):
                self.add_submission(source, name, value)
                record = compute_records(self.problem_dir, minimize=True)[KEY]
                self.assertEqual(record["source"], source)
                self.assertEqual(record["value"], value)

    def test_equal_value_is_credited_without_copying(self):
        # The curated file stays; only the attribution moves to the first submission.
        self.add_reference(REFERENCE, -100)
        self.add_submission("20260102_Later_B", FILE_NAME, -100)
        self.add_submission("20260101_Earlier_A", FILE_NAME, -100)
        record = compute_records(self.problem_dir, minimize=True)[KEY]
        self.assertEqual(record["source"], "20260101_Earlier_A")
        self.assertFalse(record["changed"])

    def test_improving_solution_replaces_the_reference_file(self):
        self.add_reference(REFERENCE, -100)
        self.add_reference("po_a050_t10_s02/po_a050_t10_s02_b020_l5e-5.bst.sol", -100)
        self.add_submission("20260101_A_B", FILE_NAME, -120, **{"Optimality Bound": "-120"})
        self.add_submission("20260102_C_D", "a050_t10_s02_b020_l5e-05", -120)
        self.assertTrue(process_problem(self.problem_dir, True, []))
        self.assertEqual(self.solution_files(), {
            f"po_a050_t10_s01/{FILE_NAME}.opt.sol": "20260101_A_B",
            "po_a050_t10_s02/po_a050_t10_s02_b020_l5e-5.bst.sol": "20260102_C_D",
        })

    def test_first_value_lands_in_the_instance_folder(self):
        self.add_submission("20260101_A_B", "po_a200_t10_orig_b050_l0", -5)
        self.assertTrue(process_problem(self.problem_dir, True, []))
        self.assertEqual(self.solution_files(),
                         {"po_a200_t10_orig/po_a200_t10_orig_b050_l0.bst.sol": "20260101_A_B"})

    def test_credit_survives_the_next_run(self):
        self.add_reference(REFERENCE, -100)
        self.add_submission("20260101_A_B", FILE_NAME, -120)
        self.assertTrue(process_problem(self.problem_dir, True, []))
        self.assertFalse(process_problem(self.problem_dir, True, []))
        record = compute_records(self.problem_dir, minimize=True)[KEY]
        self.assertEqual(record["source"], "20260101_A_B")


class TestOtherProblemRecords(BkvTestCase):
    problem = "02-labs"

    def test_instance_name_is_used_as_is(self):
        self.add_reference("labs005.bst.sol", 9)
        self.add_submission("20260101_A_B", "labs005", 2)
        self.assertTrue(process_problem(self.problem_dir, True, []))
        self.assertEqual(self.solution_files(), {"labs005.bst.sol": "20260101_A_B"})


class TestPullRequestCheck(BkvTestCase):
    def report(self, source: str) -> str:
        """Output of the pull-request check when only ``source`` was changed."""
        path = f"{self.problem}/submissions/{source}/README.md"
        out = io.StringIO()
        with (contextlib.chdir(self.root), contextlib.redirect_stdout(out),
              mock.patch.object(check_bkv_updates, "_git_changed_paths", return_value=[path])):
            self.assertEqual(
                check_bkv_updates.main(["--base", "a", "--head", "b", "--warn-only"]), 0)
        return out.getvalue()

    def test_improvement_is_reported_in_either_spelling(self):
        self.add_reference(REFERENCE, -100)
        self.add_submission("20260101_A_B", FILE_NAME, -120)
        self.add_submission("20260102_C_D", KEY, -120)
        for source in ("20260101_A_B", "20260102_C_D"):
            with self.subTest(source=source):
                self.assertIn(f"{KEY}: -120.0 < -100.0", self.report(source))

    def test_qubo_values_use_the_sign_of_the_records(self):
        # QUBO submissions store the negated objective (see submissions.py).
        self.add_reference(REFERENCE, -100)
        self.add_submission("20260101_Better_A", FILE_NAME, 120, **{"Modeling Approach": "QUBO"})
        self.add_submission("20260102_Worse_B", FILE_NAME, -120, **{"Modeling Approach": "QUBO"})
        self.assertIn(f"{KEY}: -120.0 < -100.0", self.report("20260101_Better_A"))
        self.assertNotIn(KEY, self.report("20260102_Worse_B"))


@unittest.skipUnless(PORTFOLIO_DIR.is_dir(), "portfolio data not present")
class TestPortfolioRepositoryRecords(unittest.TestCase):
    def test_repository_submissions_are_credited(self):
        config.configure(REPO_ROOT)
        records = compute_records(PORTFOLIO_DIR, minimize=True)
        self.assertTrue(any(not r["is_reference"] for r in records.values()))


if __name__ == "__main__":
    unittest.main()
