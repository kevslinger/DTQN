"""Replay evaluation episodes of saved policies into episode viewer exports.

For DTQN-kNN the export also records the external memory and each head's
retrieved neighbours at every step.
Usage: python scripts/export_episode.py --model-path results/.../model.pt --episodes 0-4
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.episode_export import export_rollout  # noqa: E402
from utils.episode_viewer import episode_ids, write_viewer  # noqa: E402

DEFAULT_OUTPUT = Path("results/episode-visualizations")


def run_name(model_path: Path) -> str:
    # results/<exp>/runs/<run>/attempt-001/model.pt -> <run>
    parent = model_path.parent
    return parent.parent.name if parent.name.startswith("attempt-") else parent.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, action="append", required=True)
    parser.add_argument("--episodes", default="0-4", help="Zero-based IDs, e.g. 0,3-5")
    parser.add_argument(
        "--eval-seed", type=int, help="Default: the run's own evaluation seed"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        selected = episode_ids(args.episodes)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for model_path in args.model_path:
        data = export_rollout(model_path, selected, args.eval_seed, args.device)
        path = args.output_dir / f"{run_name(model_path)}-eval{data['seed']}.json"
        write_viewer(path, data)
        outcomes = ", ".join(
            f"{episode['id']}:{'ok' if episode.get('success') else 'fail'}"
            for episode in data["episodes"]
        )
        print(f"Wrote {path} ({outcomes})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
