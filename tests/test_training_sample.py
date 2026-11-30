"""Which recorded training episodes are published."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_training_sample import sample_ids  # noqa: E402


class SampleIdsTests(unittest.TestCase):
    def test_first_middle_and_last_episodes(self) -> None:
        self.assertEqual(
            sample_ids(list(range(100)), 3), [0, 1, 2, 49, 50, 51, 97, 98, 99]
        )

    def test_short_runs_keep_every_episode(self) -> None:
        self.assertEqual(sample_ids([4, 5, 6], 3), [4, 5, 6])


if __name__ == "__main__":
    unittest.main()
