"""The run's progress bar: a long single task counts by its own done/total."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import status  # noqa: E402

TRAINING = {"state": "running", "progress_data": {"kind": "metadata", "done": 2350, "total": 4000, "unit": "superbatches"}}


class TaskProgressFractionTests(unittest.TestCase):
    def test_a_training_counts_its_superbatches(self) -> None:
        self.assertEqual(2350 / 4000, status.run_progress_fraction({"tasks": 1, "counts": {"done": 0}, "active": [TRAINING]}))

    def test_done_tasks_count_whole_and_running_ones_in_part(self) -> None:
        summary = {"tasks": 4, "counts": {"done": 1}, "active": [TRAINING]}
        self.assertEqual((1 + 2350 / 4000) / 4, status.run_progress_fraction(summary))

    def test_without_a_task_total_the_task_count_is_used(self) -> None:
        self.assertIsNone(status.run_progress_fraction({"tasks": 4, "counts": {"done": 1}, "active": []}))

    def test_a_waiting_task_does_not_count(self) -> None:
        waiting = {**TRAINING, "state": "waiting"}
        self.assertIsNone(status.run_progress_fraction({"tasks": 1, "counts": {"done": 0}, "active": [waiting]}))


if __name__ == "__main__":
    unittest.main()
