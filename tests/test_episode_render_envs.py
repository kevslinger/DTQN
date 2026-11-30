"""Every environment used in the experiments records its state and gets a map."""

import importlib.util
import unittest
from typing import Any, Dict, List

import envs  # noqa: F401  (registers the project environments)
from utils.episode_viewer import ACTION_NAMES, decorate_episode
from utils.experiment import make_environment
from utils.experiment_config import RunConfig
from utils.trajectories import world_state

ENVIRONMENTS = {
    "CarFlag": "DiscreteCarFlag-v0",
    "Hallway": "POMDP-hallway-episodic-v0",
    "HeavenHell": "POMDP-heavenhell_3-episodic-v0",
    "GridVerse": "gv_memory.7x7.yaml",
}


# Optional providers; CI installs neither
PROVIDERS = {
    "Hallway": "gym_pomdps",
    "HeavenHell": "gym_pomdps",
    "GridVerse": "gym_gridverse",
}


def installed(adapter: str) -> bool:
    module = PROVIDERS.get(adapter)
    return module is None or importlib.util.find_spec(module) is not None


def rollout(env_id: str, steps: int = 12) -> Dict[str, Any]:
    """A short random episode in the shape episodes_from_events produces."""
    env, _ = make_environment(RunConfig(env=env_id, max_episode_steps=250))
    env.seed(0)
    env.action_space.seed(0)
    observation = env.reset()
    world = world_state(env)
    frames: List[Dict[str, Any]] = [{"observation": observation, "world_state": world}]
    for _ in range(steps):
        action = env.action_space.sample()
        observation, reward, done, _ = env.step(action)
        frames[-1]["action"] = int(action)
        frames.append(
            {
                "observation": observation,
                "world_state": world_state(env),
                "terminal": done,
            }
        )
        if done:
            break
    env.close()
    return {
        "id": 0,
        "adapter": world["adapter"],
        "world": world,
        "context": 4,
        "frames": frames,
    }


class RenderedEnvironmentTests(unittest.TestCase):
    def test_every_environment_is_drawn_inside_its_map(self) -> None:
        for adapter, env_id in ENVIRONMENTS.items():
            with self.subTest(env=env_id):
                if not installed(adapter):
                    self.skipTest(f"{PROVIDERS[adapter]} is not installed")
                episode = decorate_episode(rollout(env_id))
                self.assertEqual(episode["adapter"], adapter)
                self.assertEqual(episode["action_names"], ACTION_NAMES[adapter])
                kind = episode["map"]["kind"]
                for frame in episode["frames"]:
                    self.assertTrue(frame["label"])
                    if kind == "grid":
                        x, y = frame["coordinate"]
                        cell = episode["map"]["cells"][y][x]
                        self.assertNotEqual(cell, "Wall", f"agent in a wall at {x},{y}")
                    else:
                        position = frame["coordinate"][0]
                        self.assertTrue(
                            episode["map"]["min"] <= position <= episode["map"]["max"]
                        )

    @unittest.skipUnless(installed("HeavenHell"), "gym_pomdps is not installed")
    def test_terminal_pomdp_step_keeps_the_last_cell(self) -> None:
        episode = rollout(ENVIRONMENTS["HeavenHell"])
        episode["frames"].append(
            {
                "observation": 0,
                "world_state": {"adapter": "HeavenHell", "state": -1},
                "terminal": True,
            }
        )
        frames = decorate_episode(episode)["frames"]
        self.assertEqual(frames[-1]["coordinate"], frames[-2]["coordinate"])

    @unittest.skipUnless(installed("GridVerse"), "gym_gridverse is not installed")
    def test_gridverse_frames_do_not_repeat_the_grid(self) -> None:
        episode = decorate_episode(rollout(ENVIRONMENTS["GridVerse"]))
        self.assertEqual(len(episode["map"]["cells"]), 7)
        self.assertTrue(all("grid" not in f["world_state"] for f in episode["frames"]))


if __name__ == "__main__":
    unittest.main()
