"""Portable episode data and spectator coordinates; never changes an environment."""

import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from utils.trajectories import json_safe

VIEWER_ROOT = Path(__file__).resolve().parents[1] / "plots" / "episode-viewer"
SUPPORTED = {"AssociativeCorridor", "PassiveTMaze", "NoisyTMaze"}


def episode_ids(value: str) -> List[int]:
    """Parse zero-based IDs such as 0,3-5 without silently accepting typos."""
    selected: Set[int] = set()
    try:
        for part in value.split(","):
            bounds = part.strip().split("-")
            if len(bounds) == 1:
                selected.add(int(bounds[0]))
            elif len(bounds) == 2:
                first, last = map(int, bounds)
                if last < first:
                    raise ValueError
                selected.update(range(first, last + 1))
            else:
                raise ValueError
        if not selected or min(selected) < 0:
            raise ValueError
    except ValueError as error:
        raise ValueError(
            "Episodes must be nonnegative IDs, for example 0,3-5"
        ) from error
    return sorted(selected)


def observation_label(adapter: str, observation: List[float], step: int) -> str:
    if adapter == "AssociativeCorridor":
        if any(observation[:4]):
            label = "ABCD"[max(range(4), key=lambda i: observation[i])]
            if observation[4]:
                return f"Query {label}"
            return f"{label} {'Up' if observation[5] > 0 else 'Down'}"
        return "Corridor"
    if step == 0:
        return f"Cue {'Up' if observation[1] > 0 else 'Down'}"
    if observation[0] == 1:
        return "Junction" if observation[1] == 0 else "Branch"
    if observation[1] != 0:
        return f"Noise {observation[1]:+.3f}"
    return "Corridor"


def decorate_episode(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Add a display-only map and coordinates to observations before each action.

    Associative up/down advances the logical position, but keeps display x fixed.
    Failed answers stay at the source; T-Maze uses its recorded collision-aware x/y.
    Future geometry is a spectator reconstruction of the episode's task layout.
    """
    adapter = episode["adapter"]
    if adapter not in SUPPORTED:
        raise ValueError(f"Episode viewer does not support {adapter}")
    frames = episode["frames"]
    world = episode["world"]
    length = int(world["corridor_length"])
    positions: List[Tuple[int, int]] = [(0, 0)]
    junctions: List[Dict[str, Any]] = []
    if adapter == "AssociativeCorridor":
        queries = {int(key): int(value) for key, value in world["queries"].items()}
        for position in range(length):
            x, y = positions[-1]
            if position in queries:
                label = queries[position]
                junctions.append({"position": position, "x": x, "y": y})
                y += int(world["directions"][label])
            else:
                x += 1
            positions.append((x, y))
        for frame in frames:
            p = int(frame["world_state"]["position"])
            frame["coordinate"] = list(positions[min(p, length)])
    else:
        positions = [(x, 0) for x in range(length + 1)]
        junctions = [{"position": length, "x": length, "y": 0}]
        for frame in frames:
            state = frame["world_state"]
            frame["coordinate"] = [int(state["x"]), int(state["y"])]
    context = episode.get("context")
    for index, frame in enumerate(frames):
        frame["step"] = index
        frame["label"] = (
            "Terminal"
            if frame.get("terminal")
            else observation_label(adapter, frame["observation"], index)
        )
        if context:
            frame["context_steps"] = list(range(max(0, index - context + 1), index + 1))
        if index + 1 < len(frames):
            frame["next_coordinate"] = frames[index + 1]["coordinate"]
    episode["map"] = {
        "height": 6 if adapter == "AssociativeCorridor" else 3,
        "width": 9,
        "positions": [list(p) for p in positions],
        "junctions": junctions,
    }
    return episode


def episodes_from_events(
    events: Iterable[Dict[str, Any]],
    selected: List[int],
    phase: str,
    context: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Stream selected historical episodes, without inventing missing model reads."""
    wanted = set(selected)
    result: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for event in events:
        if event.get("phase") != phase or event.get("episode") not in wanted:
            continue
        if event["event"] == "episode_start":
            if current is not None:
                result.append(decorate_episode(current))
            world = event["world_state"]
            current = {
                "id": event["episode"],
                "phase": phase,
                "adapter": world["adapter"],
                "world": world,
                "context": context,
                "memory_available": False,
                "complete": False,
                "frames": [],
                "memory_note": "This log contains no model retrieval records.",
            }
            current["frames"].append(
                {
                    "observation": event["observation"],
                    "world_state": world,
                }
            )
        elif current is not None and event["event"] == "step":
            frame = current["frames"][-1]
            frame.update(
                {
                    key: event.get(key)
                    for key in (
                        "action",
                        "reward",
                        "epsilon",
                        "terminated",
                        "truncated",
                        "info",
                    )
                }
            )
            current["frames"].append(
                {
                    "observation": event["next_observation"],
                    "world_state": event["world_state"],
                    "terminal": bool(event.get("terminated") or event.get("truncated")),
                }
            )
        elif current is not None and event["event"] == "episode_end":
            current.update(
                {
                    key: event.get(key)
                    for key in (
                        "success",
                        "complete",
                        "episode_return",
                        "completion_reason",
                    )
                }
            )
            result.append(decorate_episode(current))
            current = None
            if {episode["id"] for episode in result} == wanted:
                break
    if current is not None:
        result.append(decorate_episode(current))
    missing = wanted - {episode["id"] for episode in result}
    if missing:
        raise ValueError(f"Episodes {sorted(missing)} not found in phase {phase}")
    return result


def load_trajectory(
    path: Path, selected: List[int], phase: str, context: Optional[int] = None
) -> Dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        episodes = episodes_from_events(
            (json.loads(line) for line in file if line.strip()),
            selected,
            phase,
            context,
        )
    return {
        "schema_version": 1,
        "source": "recorded_trajectory",
        "source_path": str(path),
        "episodes": episodes,
    }


def write_viewer(path: Path, data: Dict[str, Any]) -> None:
    """Write one offline HTML or JSON file, only when explicitly requested."""
    encoded = json.dumps(json_safe(data), allow_nan=False, separators=(",", ":"))
    if path.suffix.lower() == ".json":
        output = encoded + "\n"
    elif path.suffix.lower() == ".html":
        template = (VIEWER_ROOT / "index.html").read_text()
        output = (
            template.replace(
                '<link rel="stylesheet" href="viewer.css">',
                "<style>" + (VIEWER_ROOT / "viewer.css").read_text() + "</style>",
            )
            .replace(
                '<script src="viewer.js"></script>',
                "<script>" + (VIEWER_ROOT / "viewer.js").read_text() + "</script>",
            )
            .replace(
                '<script id="episode-data" type="application/json">null</script>',
                '<script id="episode-data" type="application/json">'
                + encoded.replace("<", "\\u003c")
                + "</script>",
            )
        )
    else:
        raise ValueError("Output must end in .html or .json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output, encoding="utf-8")
