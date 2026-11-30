"""Read-only catalog and on-demand access to recorded runs and viewer exports."""

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple

from utils.episode_viewer import SUPPORTED, episodes_from_events

# Trajectory files kept indexed in memory; each is decompressed once
INDEXED_FILES = 4


class UnsupportedRecording(ValueError):
    """A recording of an environment the viewer cannot draw."""

    def __init__(self, adapter: str) -> None:
        super().__init__(f"Environment not supported by the viewer: {adapter}")
        self.adapter = adapter


def read_export(path: Path) -> Dict[str, Any]:
    # Archived exports are gzip-compressed JSON (.json.gz)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as file:
            text = file.read()
    else:
        text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        marker = '<script id="episode-data" type="application/json">'
        text = text.split(marker, 1)[1].split("</script>", 1)[0]
    data = json.loads(text)
    if not isinstance(data, dict) or not data.get("episodes"):
        raise ValueError("No exported episodes")
    return data


def _add_stat(stats: Dict[str, Any], phase: str, episode: int) -> None:
    if phase not in stats:
        stats[phase] = {"count": 0, "min": episode, "max": episode}
    item = stats[phase]
    item["count"] += 1
    item["min"] = min(item["min"], episode)
    item["max"] = max(item["max"], episode)


@lru_cache(maxsize=512)
def _summaries(path: str, mtime: int, size: int) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    with Path(path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            _add_stat(stats, row["phase"], int(row["episode"]))
    return stats


@lru_cache(maxsize=INDEXED_FILES)
def _trace_index(
    path: str, mtime: int, size: int
) -> Tuple[Dict[Tuple[str, int], List[str]], Optional[str]]:
    """Raw event lines per (phase, episode), from one pass over the file.

    A file cut short by an interrupted run keeps the episodes read before the
    cut and reports where it stopped.
    """
    index: Dict[Tuple[str, int], List[str]] = {}
    opener = gzip.open if path.endswith(".gz") else open
    truncated = None
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                key = (event.get("phase", ""), int(event.get("episode", -1)))
                index.setdefault(key, []).append(line)
    except (EOFError, OSError, json.JSONDecodeError) as error:
        truncated = f"Recording is cut short ({error.__class__.__name__})"
    return index, truncated


@lru_cache(maxsize=256)
def _final_success(path: str, mtime: int, size: int) -> Optional[float]:
    """Success rate at the last evaluation step of a grid run's raw records."""
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or "step" not in rows[0] or "success" not in rows[0]:
        return None
    last = max(int(row["step"]) for row in rows)
    final = [_succeeded(row["success"]) for row in rows if int(row["step"]) == last]
    return float(sum(final)) / len(final)


def _succeeded(value: Optional[str]) -> bool:
    # Grid records write 0/1, episode logs True/False
    return str(value).strip().lower() in {"1", "true", "1.0"}


def _stat_key(path: Path) -> Tuple[str, int, int]:
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


@dataclass
class Recording:
    path: Path
    phase: str
    experiment: str
    run: str
    parameters: Dict[str, Any]
    bounds: Dict[str, Any]
    exported: bool = False
    summary: Optional[Path] = None


class EpisodeLibrary:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.recordings: Dict[str, Recording] = {}
        self.lock = RLock()

    def layout(self, path: Path) -> Tuple[str, str]:
        parts = path.resolve().relative_to(self.root).parts[:-1]
        if "runs" in parts:
            parts = parts[: parts.index("runs") + 2]
        elif parts and parts[-1].startswith(("train-", "eval-")):
            parts = parts[:-1]
        return (parts[0] if parts else "Results", "/".join(parts) or "Results")

    def parameters(self, folder: Path) -> Dict[str, Any]:
        for name in ("train_metadata.json", "protocol.json", "eval_metadata.json"):
            path = folder / name
            if not path.is_file() or not path.resolve().is_relative_to(self.root):
                continue
            metadata = json.loads(path.read_text())
            if metadata.get("requested"):
                return dict(metadata["requested"])
            model = Path(metadata.get("model_path", ""))
            if model.is_absolute() and model.resolve().is_relative_to(self.root):
                adjacent = model.parent / "train_metadata.json"
                if adjacent.is_file() and adjacent.resolve().is_relative_to(self.root):
                    return dict(json.loads(adjacent.read_text()).get("requested", {}))
        return {}

    def trace_recordings(self, path: Path) -> List[Recording]:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            first = json.loads(next(stream))
        adapter = first.get("world_state", {}).get("adapter")
        if adapter not in SUPPORTED:
            raise UnsupportedRecording(str(adapter))
        prefix = "eval" if path.name.startswith("eval_") else "train"
        summary = path.parent / f"{prefix}_episodes.csv"
        has_summary = summary.is_file() and summary.resolve().is_relative_to(self.root)
        if has_summary:
            stats = _summaries(*_stat_key(summary))
        else:
            stats = {}
            with opener(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get("event") == "episode_start":
                        _add_stat(stats, event["phase"], int(event["episode"]))
        experiment, run = self.layout(path)
        parameters = self.parameters(path.parent)
        return [
            Recording(
                path,
                phase,
                experiment,
                run,
                parameters,
                bounds,
                summary=summary if has_summary else None,
            )
            for phase, bounds in stats.items()
            if bounds["count"]
        ]

    def export_recordings(self, path: Path) -> List[Recording]:
        data = read_export(path)
        source = data.get("model_path") or data.get("source_path")
        experiment, run = "Episode exports", f"Episode exports/{path.stem}"
        if source:
            source_path = Path(source).resolve()
            if source_path.is_relative_to(self.root):
                experiment, run = self.layout(source_path)
        stats: Dict[str, Any] = {}
        for episode in data["episodes"]:
            if episode.get("adapter") not in SUPPORTED:
                continue
            phase = episode.get("phase", "eval")
            _add_stat(stats, phase, int(episode["id"]))
            stats[phase].setdefault("ids", []).append(int(episode["id"]))
        parameters = dict(data.get("parameters", {}))
        if not parameters and source:
            source_path = Path(source).resolve()
            if source_path.is_relative_to(self.root):
                parameters = self.parameters(source_path.parent)
        return [
            Recording(path, phase, experiment, run, parameters, bounds, True)
            for phase, bounds in stats.items()
        ]

    def catalog(self) -> Dict[str, Any]:
        experiments: Dict[str, Any] = {}
        recordings: Dict[str, Recording] = {}
        skipped: List[str] = []
        unsupported: Dict[Tuple[str, str], int] = {}
        paths = sorted(self.root.rglob("*_trajectories.jsonl*"))
        exports = self.root / "episode-visualizations"
        if exports.is_dir():
            paths.extend(
                sorted(p for p in exports.iterdir() if p.suffix in {".html", ".json"})
            )
        for path in paths:
            if not path.is_file() or not path.resolve().is_relative_to(self.root):
                continue
            try:
                items = (
                    self.export_recordings(path)
                    if path.suffix in {".html", ".json"}
                    else self.trace_recordings(path)
                )
            except UnsupportedRecording as error:
                bucket = (self.layout(path)[0], error.adapter)
                unsupported[bucket] = unsupported.get(bucket, 0) + 1
                continue
            except (OSError, ValueError, KeyError, IndexError, StopIteration, EOFError):
                skipped.append(str(path.relative_to(self.root)))
                continue
            for item in items:
                modified = path.stat().st_mtime_ns
                experiment = experiments.setdefault(
                    item.experiment,
                    {
                        "id": item.experiment,
                        "label": item.experiment,
                        "runs": {},
                        "modified": 0,
                    },
                )
                experiment["modified"] = max(experiment["modified"], modified)
                label = item.run.removeprefix(item.experiment + "/")
                if item.parameters:
                    label = f"{item.parameters.get('model', '?')}, seed {item.parameters.get('training_seed', '?')} · {label}"
                run = experiment["runs"].setdefault(
                    item.run,
                    {
                        "id": item.run,
                        "label": label,
                        "phases": [],
                        "modified": 0,
                        "success": self.run_success(item.run),
                    },
                )
                # An interrupted attempt may lack metadata; name the run after one that has it
                if item.parameters and not run.get("named"):
                    run["label"], run["named"] = label, True
                    for field in ("model", "training_seed"):
                        run[field] = item.parameters.get(field)
                run["modified"] = max(run["modified"], modified)
                identity = str(path.relative_to(self.root)) + ":" + item.phase
                key = hashlib.sha256(identity.encode()).hexdigest()[:20]
                recordings[key] = item
                suffix = (
                    f" · {path.stem} (export)"
                    if item.exported
                    else f" · {path.parent.name}"
                    if path.parent.name.startswith(("train-", "eval-", "attempt-"))
                    else ""
                )
                run["phases"].append(
                    {
                        "id": key,
                        "phase": item.phase,
                        "label": item.phase + suffix,
                        "episodes": item.bounds,
                        "source": "export" if item.exported else "recording",
                    }
                )
        ordered = sorted(
            experiments.values(), key=lambda e: e["modified"], reverse=True
        )
        for experiment in ordered:
            experiment["runs"] = sorted(
                experiment["runs"].values(), key=lambda r: r["modified"], reverse=True
            )
            for run in experiment["runs"]:
                run.pop("named", None)
                run["phases"].sort(
                    key=lambda p: (
                        p["source"] == "export",
                        {"train": 0, "prefill": 1, "eval": 2}.get(p["phase"], 3),
                        p["label"],
                    )
                )
        with self.lock:
            self.recordings = recordings
        return {
            "schema_version": 1,
            "experiments": ordered,
            "skipped": skipped,
            "unsupported": [
                {"experiment": experiment, "adapter": adapter, "recordings": count}
                for (experiment, adapter), count in sorted(unsupported.items())
            ],
        }

    def run_success(self, run: str) -> Optional[float]:
        """Final evaluation success of a grid run: <exp>/raw/<run_id>.csv."""
        parts = run.split("/")
        if len(parts) < 2 or parts[-2] != "runs":
            return None
        raw = self.root.joinpath(*parts[:-2], "raw", f"{parts[-1]}.csv")
        if not raw.is_file() or not raw.resolve().is_relative_to(self.root):
            return None
        try:
            return _final_success(*_stat_key(raw))
        except (OSError, ValueError, KeyError):
            return None

    def _recording(self, recording_id: str) -> Recording:
        with self.lock:
            item = self.recordings.get(recording_id)
        if item is None:
            raise KeyError("Recording not found; refresh the run list")
        if not item.path.resolve().is_relative_to(self.root):
            raise KeyError("Recording is outside the results directory")
        return item

    def outcomes(self, recording_id: str) -> List[Tuple[int, bool]]:
        """(episode, success) for every saved episode of one recording phase."""
        item = self._recording(recording_id)
        if item.exported:
            data = read_export(item.path)
            return sorted(
                (int(ep["id"]), bool(ep.get("success")))
                for ep in data["episodes"]
                if ep.get("phase", "eval") == item.phase and "success" in ep
            )
        if item.summary is not None:
            with item.summary.open(newline="", encoding="utf-8") as file:
                return sorted(
                    (int(row["episode"]), _succeeded(row.get("success")))
                    for row in csv.DictReader(file)
                    if row["phase"] == item.phase
                )
        return []

    def episode(self, recording_id: str, episode: int) -> Dict[str, Any]:
        item = self._recording(recording_id)
        if episode < item.bounds["min"] or episode > item.bounds["max"]:
            raise KeyError("Episode number is outside this phase")
        if item.exported:
            data = self._export_episode(*_stat_key(item.path), item.phase, episode)
        else:
            with self.lock:
                # One decompression per file; concurrent requests wait for it
                index, truncated = _trace_index(*_stat_key(item.path))
            lines = index.get((item.phase, episode))
            if not lines:
                raise ValueError(truncated or "Episode not found in this recording")
            data = {
                "schema_version": 1,
                "source": "recorded_trajectory",
                "source_path": str(item.path),
                "episodes": episodes_from_events(
                    (json.loads(line) for line in lines),
                    [episode],
                    item.phase,
                    item.parameters.get("context"),
                ),
            }
        return {
            **data,
            "experiment": item.experiment,
            "run": item.run,
            "parameters": item.parameters,
            "recording_id": recording_id,
        }

    @staticmethod
    @lru_cache(maxsize=32)
    def _export_episode(
        path: str, mtime: int, size: int, phase: str, episode: int
    ) -> Dict[str, Any]:
        data = read_export(Path(path))
        matches = [
            ep
            for ep in data["episodes"]
            if ep.get("phase", "eval") == phase and ep["id"] == episode
        ]
        if not matches:
            raise KeyError("Episode is not included in this export")
        return {**data, "episodes": matches}
