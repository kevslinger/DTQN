"""Per-task model comparison for the published site, from the grid's raw records.

Each run's evaluation is averaged per step exactly as in the paper's analysis
(analysis.metrics.evaluation_means); configurations are then compared per task
with a bootstrap interval over training seeds. Tasks may have different numbers
of seeds, so runs still in progress simply leave a task with fewer seeds.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis.metrics import (
    ALGORITHM_FIELDS,
    SCORE_KINDS,
    TASK_FIELDS,
    evaluation_means,
    normalize_per_task,
)
from evaluation.records import EpisodeRecord, read_records

BOOTSTRAP_REPLICATIONS = 10_000
BOOTSTRAP_SEED = 0
METRICS = {"success": "success_rate", "return": "normalized_return"}
TASK_NAMES = {
    "PassiveTMaze-v0": "Passive T-Maze",
    "NoisyTMaze-v0": "Noisy T-Maze",
    "AssociativeCorridor-v0": "Associative Corridor",
    "DiscreteCarFlag-v0": "Car Flag",
    "POMDP-hallway-episodic-v0": "Hallway",
    "POMDP-heavenhell_3-episodic-v0": "HeavenHell",
    "gv_memory.7x7.yaml": "GridVerse Memory 7x7",
}
CORRIDORS = {"PassiveTMaze-v0", "NoisyTMaze-v0", "AssociativeCorridor-v0"}
TASK_ORDER = [
    "PassiveTMaze-v0",
    "NoisyTMaze-v0",
    "AssociativeCorridor-v0",
    "POMDP-hallway-episodic-v0",
    "POMDP-heavenhell_3-episodic-v0",
    "gv_memory.7x7.yaml",
    "DiscreteCarFlag-v0",
]

Key = Tuple[Any, ...]


def task_name(env: str, corridor_length: int) -> str:
    name = TASK_NAMES.get(env, env)
    return f"{name} · corridor {corridor_length}" if env in CORRIDORS else name


def configuration_name(model: str, context: int, layers: int) -> str:
    if model == "DQN":
        return "DQN"
    return f"{model} · context {context} · {layers} layers"


def bootstrap_interval(
    values: Sequence[float], rng: np.random.Generator
) -> List[float]:
    """95% percentile bootstrap interval of the mean over seeds."""
    data = np.asarray(values, dtype=np.float64)
    if len(data) < 2 or np.all(data == data[0]):
        mean = float(data.mean())
        return [mean, mean]
    samples = rng.choice(data, size=(BOOTSTRAP_REPLICATIONS, len(data)), replace=True)
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def load_records(results_dirs: Sequence[Path]) -> List[EpisodeRecord]:
    """Raw records of each experiment directory given (e.g. results/v2)."""
    records: List[EpisodeRecord] = []
    for results_dir in results_dirs:
        for path in sorted((results_dir / "raw").glob("*.csv")):
            records.extend(read_records(path))
    return records


def summarize(
    records: Sequence[EpisodeRecord],
    baselines: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """results.json: tasks -> configurations -> per-step means, intervals, seeds."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    tasks: Dict[Key, Dict[str, Any]] = {}
    for metric, score in METRICS.items():
        kind = SCORE_KINDS[score]
        means = evaluation_means(records, kind)
        if kind.normalize:
            # The random policy's return goes on the same per-task scale as the runs
            for task, (low, high) in _task_bounds(means).items():
                entry = tasks.setdefault(task, _task_entry(task, baselines))
                raw = entry["random"].get("return")
                if raw is not None:
                    entry["random"]["return"] = (
                        (raw - low) / (high - low) if high > low else 0.0
                    )
            means = normalize_per_task(means)
        series: Dict[Tuple[Key, Key], Dict[int, Dict[int, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for (algorithm, task, seed, step), value in means.items():
            series[(task, algorithm)][step][seed] = value
        for (task, algorithm), steps in series.items():
            entry = tasks.setdefault(task, _task_entry(task, baselines))
            config = entry["configurations"].setdefault(
                algorithm, _configuration_entry(algorithm)
            )
            ordered = sorted(steps)
            config["steps"] = ordered
            config[metric] = {
                "mean": [float(np.mean(list(steps[s].values()))) for s in ordered],
                "interval": [
                    bootstrap_interval(list(steps[s].values()), rng) for s in ordered
                ],
                "seeds": {
                    str(seed): [steps[s].get(seed) for s in ordered]
                    for seed in sorted({seed for s in ordered for seed in steps[s]})
                },
            }
    ordered_tasks = sorted(tasks.values(), key=lambda item: item["order"])
    for item in ordered_tasks:
        item.pop("order")
        item["configurations"] = sorted(
            item["configurations"].values(), key=lambda c: c["order"]
        )
        for config in item["configurations"]:
            config.pop("order")
    return {"schema_version": 1, "tasks": ordered_tasks}


def _task_bounds(means: Dict[Any, float]) -> Dict[Key, Tuple[float, float]]:
    by_task: Dict[Key, List[float]] = defaultdict(list)
    for (_, task, _, _), value in means.items():
        by_task[task].append(value)
    return {task: (min(values), max(values)) for task, values in by_task.items()}


def _task_entry(
    task: Key, baselines: Optional[Dict[str, Dict[str, float]]]
) -> Dict[str, Any]:
    env, corridor = (
        task[TASK_FIELDS.index("env")],
        task[TASK_FIELDS.index("corridor_length")],
    )
    baseline = dict((baselines or {}).get(env, {}))
    return {
        "id": f"{env}|{corridor}",
        "name": task_name(env, corridor),
        "env": env,
        "random": baseline,
        "configurations": {},
        "order": (TASK_ORDER.index(env) if env in TASK_ORDER else 99, corridor),
    }


def _configuration_entry(algorithm: Key) -> Dict[str, Any]:
    model, context, layers = (
        algorithm[ALGORITHM_FIELDS.index(f)] for f in ALGORITHM_FIELDS
    )
    rank = ["DTQN-kNN", "DTQN-kNN-cached", "DTQN", "DRQN", "DQN"]
    return {
        "id": f"{model}|{context}|{layers}",
        "name": configuration_name(model, context, layers),
        "model": model,
        "context": context,
        "layers": layers,
        # Memoryless DQN last; otherwise by context, layers, then kNN before its baseline
        "order": (
            model == "DQN",
            context,
            layers,
            rank.index(model) if model in rank else 9,
        ),
    }


def load_baselines(path: Path) -> Optional[Dict[str, Dict[str, float]]]:
    if not path.is_file():
        return None
    data: Dict[str, Dict[str, float]] = json.loads(path.read_text())
    return data
