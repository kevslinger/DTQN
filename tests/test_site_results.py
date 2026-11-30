"""Per-task model comparison published on the site."""

import tempfile
import unittest
from pathlib import Path
from typing import List

import numpy as np

from evaluation.records import EpisodeRecord, write_records
from utils.site_results import (
    bootstrap_interval,
    load_baselines,
    load_records,
    summarize,
)


def run_records(
    model: str, env: str, seed: int, successes_per_step: List[List[bool]]
) -> List[EpisodeRecord]:
    records = []
    for index, successes in enumerate(successes_per_step):
        for episode, success in enumerate(successes):
            records.append(
                EpisodeRecord(
                    model=model,
                    env=env,
                    context=6,
                    layers=2,
                    corridor_length=10,
                    train_seed=seed,
                    eval_seed=10_000 + seed,
                    step=(index + 1) * 1000,
                    episode=episode,
                    success=success,
                    episode_return=1.0 if success else -1.0,
                    episode_length=11,
                    goal_side=None,
                    chosen_side=None,
                )
            )
    return records


class SiteResultsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        raw = Path(self.temp.name) / "grid" / "raw"
        raw.mkdir(parents=True)
        # T-Maze with 3 seeds, Car Flag with 2: tasks may differ in seed count
        for seed in (1, 2, 3):
            write_records(
                raw / f"knn-{seed}.csv",
                run_records(
                    "DTQN-kNN", "PassiveTMaze-v0", seed, [[False, True], [True, True]]
                ),
            )
            write_records(
                raw / f"dtqn-{seed}.csv",
                run_records(
                    "DTQN", "PassiveTMaze-v0", seed, [[False, False], [True, False]]
                ),
            )
        for seed in (1, 2):
            write_records(
                raw / f"car-{seed}.csv",
                run_records("DTQN", "DiscreteCarFlag-v0", seed, [[seed == 1, False]]),
            )
        self.records = load_records([Path(self.temp.name) / "grid"])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_per_step_means_and_seed_counts(self) -> None:
        results = summarize(
            self.records, {"PassiveTMaze-v0": {"success": 0.0, "guess": 0.5}}
        )
        maze, car = results["tasks"]
        self.assertEqual(maze["name"], "Passive T-Maze · corridor 10")
        knn, dtqn = maze["configurations"]
        self.assertEqual(knn["model"], "DTQN-kNN")
        self.assertEqual(knn["steps"], [1000, 2000])
        self.assertEqual(knn["success"]["mean"], [0.5, 1.0])
        self.assertEqual(dtqn["success"]["mean"], [0.0, 0.5])
        self.assertEqual(len(knn["success"]["seeds"]), 3)
        self.assertEqual(len(car["configurations"][0]["success"]["seeds"]), 2)
        self.assertEqual(maze["random"]["guess"], 0.5)

    def test_interval_contains_the_mean_and_collapses_when_seeds_agree(self) -> None:
        rng = np.random.default_rng(0)
        low, high = bootstrap_interval([0.2, 0.5, 0.9], rng)
        self.assertLessEqual(low, np.mean([0.2, 0.5, 0.9]))
        self.assertGreaterEqual(high, np.mean([0.2, 0.5, 0.9]))
        self.assertEqual(bootstrap_interval([1.0, 1.0, 1.0], rng), [1.0, 1.0])

    def test_missing_baselines_are_tolerated(self) -> None:
        self.assertIsNone(load_baselines(Path(self.temp.name) / "missing.json"))
        results = summarize(self.records, None)
        self.assertEqual(results["tasks"][0]["random"], {})


if __name__ == "__main__":
    unittest.main()
