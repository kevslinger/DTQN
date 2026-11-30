"""Build a static copy of the episode viewer from exports, e.g. for GitHub Pages.

The page needs no server: it reads catalog.json and loads one episode file at a time.
Usage: python scripts/build_viewer_site.py --export results/episode-visualizations/X.json
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.episode_library import read_export  # noqa: E402
from utils.episode_viewer import VIEWER_ROOT, write_viewer  # noqa: E402
from utils.site_results import load_baselines, load_records, summarize  # noqa: E402

DEFAULT_EXPORTS = Path("results/episode-visualizations")
# Archived checkpoint replays (versioned, not published by default)
ARCHIVED_REPLAYS = Path("episodes/checkpoint-replays")
ASSETS = ("index.html", "viewer.js", "viewer.css")
RESULTS_ASSETS = ("results.html", "results.js")
DEFAULT_BASELINES = Path("episodes/random_baselines.json")


TASK_NAMES = {
    "PassiveTMaze-v0": "Passive T-Maze",
    "NoisyTMaze-v0": "Noisy T-Maze",
    "AssociativeCorridor-v0": "Associative Corridor",
    "DiscreteCarFlag-v0": "Car Flag",
    "POMDP-hallway-episodic-v0": "Hallway",
    "POMDP-heavenhell_3-episodic-v0": "HeavenHell",
    "gv_memory.7x7.yaml": "GridVerse Memory 7x7",
}


def labelled(data: Dict[str, Any]) -> Dict[str, Any]:
    """Group published exports by task and name runs by model and seed."""
    parameters = data.get("parameters", {})
    env = parameters.get("env", "Episodes")
    task = TASK_NAMES.get(env, env)
    if "TMaze" in env or "Corridor" in env:
        task += f" · corridor {parameters.get('corridor_length', '?')}"
    layers = parameters.get("layers")
    context = parameters.get("context", "?")
    data["experiment"] = f"{task} · context {context}" + (
        f" · {layers} layers" if layers and parameters.get("model") != "DQN" else ""
    )
    # Checkpoint replays carry the kNN memory reads; list them apart from training
    if data.get("source") == "checkpoint_rollout":
        data["experiment"] += " · memory reads"
    data["run"] = (
        f"{parameters.get('model', 'model')} · seed {parameters.get('training_seed', '?')}"
    )
    # Local paths mean nothing on the published page
    data.pop("model_path", None)
    data.pop("source_path", None)
    return data


def site_catalog(exports: List[Path], output: Path) -> Dict[str, Any]:
    """Write one file per episode and a catalog in the shape of /api/catalog."""
    experiments: Dict[str, Dict[str, Any]] = {}
    for path in exports:
        data = labelled(read_export(path))
        episodes = data.pop("episodes")
        phase_id = path.name.removesuffix(".gz").removesuffix(".json")
        folder = output / "episodes" / phase_id
        folder.mkdir(parents=True)
        for episode in episodes:
            write_viewer(
                folder / f"{episode['id']}.json", {**data, "episodes": [episode]}
            )
        ids = sorted(int(episode["id"]) for episode in episodes)
        phase = episodes[0].get("phase", "eval")
        replay = data.get("source") == "checkpoint_rollout"
        experiment = experiments.setdefault(
            data["experiment"],
            {"id": data["experiment"], "label": data["experiment"], "runs": []},
        )
        # One run per model and seed, with a phase per published export
        run = next((r for r in experiment["runs"] if r["id"] == data["run"]), None)
        if run is None:
            run = {
                "id": data["run"],
                "label": data["run"],
                "training_seed": data.get("parameters", {}).get("training_seed"),
                "phases": [],
            }
            experiment["runs"].append(run)
        run["phases"].append(
            {
                "id": phase_id,
                "phase": phase,
                "label": f"{phase} · checkpoint replay"
                if replay
                else f"{phase} · first, middle and last episodes",
                "episodes": {
                    "ids": ids,
                    "min": ids[0],
                    "max": ids[-1],
                    "count": len(ids),
                },
                "outcomes": [
                    [int(episode["id"]), bool(episode.get("success"))]
                    for episode in episodes
                ],
            }
        )
    return {"schema_version": 1, "experiments": list(experiments.values())}


def link_results(results: Dict[str, Any], catalog: Dict[str, Any]) -> None:
    """Point each configuration to its published episodes, when there are any."""
    runs = {
        (experiment["id"], run["id"])
        for experiment in catalog["experiments"]
        for run in experiment["runs"]
    }
    for task in results["tasks"]:
        for config in task["configurations"]:
            parameters = {
                "env": task["env"],
                "corridor_length": int(task["id"].split("|")[1]),
                "context": config["context"],
                "layers": config["layers"],
                "model": config["model"],
                "training_seed": 1,
            }
            experiment = labelled({"parameters": parameters})["experiment"]
            for suffix in (" · memory reads", ""):
                run = f"{config['model']} · seed 1"
                if (experiment + suffix, run) in runs:
                    config["episodes"] = {"e": experiment + suffix, "r": run}
                    break


def versioned(page: Path, assets: List[str]) -> None:
    # Versioned asset URLs, so returning visitors never mix old and new files
    html = page.read_text(encoding="utf-8")
    for asset in assets:
        digest = hashlib.sha256((VIEWER_ROOT / asset).read_bytes()).hexdigest()[:10]
        html = html.replace(f'"{asset}"', f'"{asset}?v={digest}"')
    page.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        type=Path,
        action="append",
        help=f"Export to publish (default: every .json in {DEFAULT_EXPORTS})",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("site"))
    parser.add_argument(
        "--results-dir",
        type=Path,
        action="append",
        help="Experiment directory with raw/ records (e.g. results/v2); adds the Results page",
    )
    parser.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    args = parser.parse_args()
    exports = args.export or sorted(DEFAULT_EXPORTS.glob("*.json"))
    if not exports:
        parser.error("No exports found; create them with scripts/export_episode.py")
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)
    for asset in ASSETS:
        shutil.copy(VIEWER_ROOT / asset, args.output_dir / asset)
    versioned(args.output_dir / "index.html", ["viewer.js", "viewer.css"])
    # GitHub Pages would otherwise run Jekyll over the files
    (args.output_dir / ".nojekyll").touch()
    catalog = site_catalog(exports, args.output_dir)
    if args.results_dir:
        results = summarize(
            load_records(args.results_dir), load_baselines(args.baselines)
        )
        link_results(results, catalog)
        (args.output_dir / "results.json").write_text(json.dumps(results) + "\n")
        for asset in RESULTS_ASSETS:
            shutil.copy(VIEWER_ROOT / asset, args.output_dir / asset)
        versioned(args.output_dir / "results.html", ["results.js", "viewer.css"])
        catalog["has_results"] = True
    (args.output_dir / "catalog.json").write_text(json.dumps(catalog) + "\n")
    print(f"Wrote {args.output_dir} with {len(exports)} export(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
