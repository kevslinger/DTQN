"""Portable episode data and spectator coordinates; never changes an environment."""

import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from utils.trajectories import json_safe

VIEWER_ROOT = Path(__file__).resolve().parents[1] / "plots" / "episode-viewer"
CORRIDORS = {"AssociativeCorridor", "PassiveTMaze", "NoisyTMaze"}
SUPPORTED = CORRIDORS | {"CarFlag", "Hallway", "HeavenHell", "GridVerse"}

ACTION_NAMES = {
    "CarFlag": ["Push left", "Coast", "Push right"],
    "Hallway": ["Stay", "Forward", "Turn right", "Turn around", "Turn left"],
    "HeavenHell": ["Up", "Down", "Right", "Left"],
    "GridVerse": [
        "Forward",
        "Backward",
        "Strafe left",
        "Strafe right",
        "Turn left",
        "Turn right",
    ],
}
CORRIDOR_ACTIONS = ["Right", "Up", "Left", "Down"]

# HeavenHell-3: state -> (x, y) on a 7 x 5 grid; states 14-27 repeat 0-13 with
# heaven and hell swapped (gym_pomdps heavenhell_3.pomdp)
HEAVENHELL_CELLS = {
    0: (3, 3), 1: (3, 2), 2: (3, 1), 3: (3, 0), 4: (2, 0), 5: (1, 0), 6: (0, 0),
    7: (4, 0), 8: (5, 0), 9: (6, 0), 10: (3, 4), 11: (4, 4), 12: (5, 4), 13: (6, 4),
}  # fmt: skip
# Hallway: state = cell * 4 + heading; cells 0-10 along the top row, 11-14 below
HALLWAY_CELLS = [(x, 0) for x in range(11)] + [(2, 1), (4, 1), (6, 1), (8, 1)]
HEADINGS = ["N", "E", "S", "W"]
GRIDVERSE_HEADINGS = {"FORWARD": "N", "BACKWARD": "S", "LEFT": "W", "RIGHT": "E"}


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


def heavenhell_layout(variant: int) -> List[List[str]]:
    cells = [["Wall"] * 7 for _ in range(5)]
    for x, y in HEAVENHELL_CELLS.values():
        cells[y][x] = "Floor"
    heaven, hell = ((0, 0), (6, 0)) if variant == 0 else ((6, 0), (0, 0))
    cells[heaven[1]][heaven[0]] = "Heaven"
    cells[hell[1]][hell[0]] = "Hell"
    cells[4][6] = "Priest"
    return cells


def hallway_layout() -> List[List[str]]:
    # Landmarks are seen facing south from the cells above the side openings
    cells = [["Floor"] * 11, ["Wall"] * 11]
    for x in (2, 4, 6, 8):
        cells[0][x] = "Landmark"
    for x in (2, 4, 6):
        cells[1][x] = "Floor"
    cells[1][8] = "Goal"
    return cells


def _valid_state(value: Any) -> bool:
    # gym_pomdps sets the state to -1 once the episode has ended
    return isinstance(value, int) and value >= 0


def labelled_frame(adapter: str, frame: Dict[str, Any], index: int) -> str:
    """What the agent observes at this frame, in words."""
    observation = frame["observation"]
    if adapter == "CarFlag":
        signal = observation[2] if len(observation) > 2 else 0
        if signal:
            return f"Priest: heaven {'right' if signal > 0 else 'left'}"
        return "Driving"
    if adapter == "HeavenHell":
        return {13: "Priest: heaven left", 14: "Priest: heaven right", 15: "Start"}.get(
            int(observation), "Corridor"
        )
    if adapter == "Hallway":
        value = int(observation)
        if 16 <= value <= 19:
            return f"Landmark {value - 15}"
        if value == 20:
            return "Goal"
        if value == 21:
            return "Start"
        walls = [side for bit, side in zip((8, 4, 2, 1), "FRBL") if value & bit]
        return "Walls " + ("".join(walls) or "none")
    if adapter == "GridVerse":
        colors = {1: "red", 2: "green", 3: "blue", 4: "yellow"}
        values = [int(v) for v in observation]
        beacon = next((v - 10 for v in values if 11 <= v <= 14), None)
        if beacon is not None:
            return f"Beacon {colors[beacon]}"
        if any(5 <= v <= 8 for v in values):
            return "Exit in view"
        return "Corridor"
    return observation_label(adapter, observation, index)


def decorate_grid_world(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Map and agent cell for Hallway, HeavenHell and GridVerse."""
    adapter = episode["adapter"]
    frames = episode["frames"]
    previous: Optional[Tuple[List[int], str]] = None
    cells: List[List[str]] = []
    for frame in frames:
        state = frame["world_state"]
        place: Optional[Tuple[List[int], str]] = None
        if adapter == "GridVerse" and "agent" in state:
            y, x, heading = state["agent"]
            place = ([int(x), int(y)], GRIDVERSE_HEADINGS.get(heading, "N"))
            cells = cells or state["grid"]
        elif adapter in {"Hallway", "HeavenHell"} and _valid_state(state.get("state")):
            value = int(state["state"])
            if adapter == "Hallway":
                place = (list(HALLWAY_CELLS[value // 4]), HEADINGS[value % 4])
            else:
                place = (list(HEAVENHELL_CELLS[value % 14]), "N")
                cells = cells or heavenhell_layout(value // 14)
        # The episode's end leaves no state; stay where the agent was
        place = place or previous or ([0, 0], "N")
        frame["coordinate"], frame["heading"] = place
        previous = place
        # The grid is static, so frames do not repeat it
        state.pop("grid", None)
    if adapter == "Hallway":
        cells = hallway_layout()
    episode["map"] = {
        "kind": "grid",
        "width": len(cells[0]) if cells else 1,
        "height": len(cells),
        "cells": cells,
    }
    return episode


def decorate_track(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Car Flag: a 1-D road with heaven and hell flags and the priest zone."""
    world = episode["world"]
    for frame in episode["frames"]:
        position, velocity = frame["world_state"]["state"][:2]
        frame["coordinate"] = [float(position), 0]
        frame["velocity"] = float(velocity)
    priest, delta = float(world["priest_position"]), float(world["priest_delta"])
    episode["map"] = {
        "kind": "track",
        "min": float(world["min_position"]),
        "max": float(world["max_position"]),
        "heaven": float(world["heaven_position"]),
        "hell": float(world["hell_position"]),
        "priest": [priest - delta, priest + delta],
    }
    return episode


def decorate_episode(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Add a display-only map, coordinates and labels for any supported task."""
    adapter = episode["adapter"]
    if adapter not in SUPPORTED:
        raise ValueError(f"Episode viewer does not support {adapter}")
    if adapter in CORRIDORS:
        decorate_corridor(episode)
    elif adapter == "CarFlag":
        decorate_track(episode)
    else:
        decorate_grid_world(episode)
    frames = episode["frames"]
    context = episode.get("context")
    for index, frame in enumerate(frames):
        frame["step"] = index
        frame["label"] = (
            "Terminal"
            if frame.get("terminal")
            else labelled_frame(adapter, frame, index)
        )
        if context:
            frame["context_steps"] = list(range(max(0, index - context + 1), index + 1))
        if index + 1 < len(frames):
            frame["next_coordinate"] = frames[index + 1]["coordinate"]
    episode["action_names"] = ACTION_NAMES.get(adapter, CORRIDOR_ACTIONS)
    return episode


def decorate_corridor(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Add a display-only map and coordinates to observations before each action.

    Associative up/down advances the logical position, but keeps display x fixed.
    Failed answers stay at the source; T-Maze uses its recorded collision-aware x/y.
    Future geometry is a spectator reconstruction of the episode's task layout.
    """
    adapter = episode["adapter"]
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
    episode["map"] = {
        "kind": "corridor",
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
