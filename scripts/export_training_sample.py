"""Export a sample of each run's recorded training episodes for the episode viewer.

Training recordings hold thousands of episodes per run, too many to publish.
This keeps the first, middle and last few, which show how behaviour changes as
the agent learns. Only environments whose recordings carry their state can be
drawn (T-Maze, Associative Corridor, Car Flag).
Usage: python scripts/export_training_sample.py --runs-dir results/v2/runs
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.episode_export import compact_frame  # noqa: E402
from utils.episode_viewer import SUPPORTED, load_trajectory, write_viewer  # noqa: E402

DEFAULT_OUTPUT = Path("results/episode-visualizations")


def sample_ids(ids: List[int], per_part: int) -> List[int]:
    """The first, middle and last `per_part` episodes, in order."""
    if len(ids) <= 3 * per_part:
        return ids
    middle = len(ids) // 2 - per_part // 2
    picked = ids[:per_part] + ids[middle : middle + per_part] + ids[-per_part:]
    return sorted(set(picked))


def latest_recording(run: Path) -> Optional[Path]:
    """The last attempt that finished with its metadata and trajectory."""
    for attempt in sorted(run.glob("attempt-*"), reverse=True):
        if (attempt / "train_metadata.json").is_file() and (
            attempt / "train_trajectories.jsonl.gz"
        ).is_file():
            return attempt
    return None


def export_run(attempt: Path, per_part: int) -> Optional[Dict[str, Any]]:
    requested = json.loads((attempt / "train_metadata.json").read_text())["requested"]
    with (attempt / "train_episodes.csv").open(newline="", encoding="utf-8") as file:
        # Training stops mid-episode; keep only episodes that ran to their end
        ids = [
            int(row["episode"])
            for row in csv.DictReader(file)
            if row["phase"] == "train" and row.get("complete", "True") == "True"
        ]
    if not ids:
        return None
    data = load_trajectory(
        attempt / "train_trajectories.jsonl.gz",
        sample_ids(ids, per_part),
        "train",
        int(requested["context"]),
    )
    for episode in data["episodes"]:
        if episode["adapter"] not in SUPPORTED:
            return None
        for frame in episode["frames"]:
            compact_frame(frame, episode["adapter"])
    data.pop("source_path", None)
    data["parameters"] = requested
    data["note"] = (
        f"Training episodes {ids[0]}–{ids[-1]}: first, middle and last {per_part}."
    )
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, action="append", required=True)
    parser.add_argument("--per-part", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for runs_dir in args.runs_dir:
        for run in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
            attempt = latest_recording(run)
            if attempt is None:
                continue
            try:
                data = export_run(attempt, args.per_part)
            except (OSError, ValueError, KeyError, EOFError) as error:
                print(f"Skipped {run.name}: {error}", flush=True)
                continue
            if data is None:
                continue
            path = args.output_dir / f"{run.name}-train-sample.json"
            write_viewer(path, data)
            print(f"Wrote {path.name} ({len(data['episodes'])} episodes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
