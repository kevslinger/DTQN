"""Run catalog, episode index and outcomes behind the episode viewer."""

import csv
import gzip
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from envs.passive_tmaze import PassiveTMaze
from utils.episode_library import EpisodeLibrary
from utils.trajectories import TrajectoryWriter, world_state

RUN = "DTQN-PassiveTMaze-v0-seed1-abc"


def record_episodes(folder: Path, successes: List[bool]) -> None:
    """Short T-Maze recordings plus their episode summary, as training writes them."""
    folder.mkdir(parents=True)
    env = PassiveTMaze(2)
    env.seed(0)
    with TrajectoryWriter(folder / "train_trajectories.jsonl.gz") as trace:
        for episode, _ in enumerate(successes):
            observation = env.reset()
            trace.write(
                "episode_start",
                phase="train",
                episode=episode,
                observation=observation,
                world_state=world_state(env),
            )
            done, length = False, 0
            while not done:
                before = observation
                observation, reward, done, info = env.step(0)
                length += 1
                trace.write(
                    "step",
                    phase="train",
                    episode=episode,
                    episode_step=length,
                    observation=before,
                    next_observation=observation,
                    action=0,
                    reward=reward,
                    terminated=done,
                    truncated=False,
                    info=info,
                    world_state=world_state(env),
                )
            trace.write("episode_end", phase="train", episode=episode)
    with (folder / "train_episodes.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["phase", "episode", "success"])
        for episode, success in enumerate(successes):
            writer.writerow(["train", episode, success])


class EpisodeLibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runs = self.root / "exp" / "runs" / RUN
        record_episodes(self.runs / "attempt-001", [False, True, False])
        record_episodes(self.runs / "attempt-002", [True])
        raw = self.root / "exp" / "raw"
        raw.mkdir()
        # Grid records store success as 0/1; only the last step counts
        (raw / f"{RUN}.csv").write_text(
            "step,episode,success\n10,0,0\n10,1,0\n20,0,1\n20,1,0\n"
        )
        other = self.root / "other" / "runs" / "car" / "attempt-001"
        other.mkdir(parents=True)
        with gzip.open(other / "train_trajectories.jsonl.gz", "wt") as file:
            file.write(
                '{"event":"episode_start","world_state":{"adapter":"observation_only"}}\n'
            )
        self.library = EpisodeLibrary(self.root)
        self.catalog = self.library.catalog()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_entry(self) -> Dict[str, Any]:
        run: Dict[str, Any] = self.catalog["experiments"][0]["runs"][0]
        return run

    def test_unsupported_environments_are_listed(self) -> None:
        self.assertEqual(
            self.catalog["unsupported"],
            [{"experiment": "other", "adapter": "observation_only", "recordings": 1}],
        )

    def test_attempts_are_labelled_separately(self) -> None:
        labels = sorted(phase["label"] for phase in self.run_entry()["phases"])
        self.assertEqual(labels, ["train · attempt-001", "train · attempt-002"])

    def test_run_success_reads_the_last_evaluation_step(self) -> None:
        self.assertEqual(self.run_entry()["success"], 0.5)

    def test_outcomes_and_indexed_episodes(self) -> None:
        phase = next(
            p for p in self.run_entry()["phases"] if p["label"].endswith("001")
        )
        self.assertEqual(
            self.library.outcomes(phase["id"]), [(0, False), (1, True), (2, False)]
        )
        first = self.library.episode(phase["id"], 2)
        again = self.library.episode(phase["id"], 2)
        self.assertEqual(first["episodes"][0]["id"], 2)
        self.assertEqual(first["episodes"], again["episodes"])


if __name__ == "__main__":
    unittest.main()
