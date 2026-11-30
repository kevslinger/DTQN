"""Success and return of a uniformly random policy, the site's reference line.

Same environments and step limits as the grids, on the evaluation seeds of
training seeds 1-5 with 100 episodes each.
Usage: python scripts/random_baselines.py --output episodes/random_baselines.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import envs  # noqa: E402,F401  (registers the project environments)
from utils.experiment import episode_success, make_environment  # noqa: E402
from utils.experiment_config import RunConfig  # noqa: E402

CONFIGS = {
    "PassiveTMaze-v0": RunConfig(env="PassiveTMaze-v0", corridor_length=10),
    "POMDP-hallway-episodic-v0": RunConfig(
        env="POMDP-hallway-episodic-v0", max_episode_steps=250
    ),
    "POMDP-heavenhell_3-episodic-v0": RunConfig(
        env="POMDP-heavenhell_3-episodic-v0", max_episode_steps=250
    ),
    "gv_memory.7x7.yaml": RunConfig(env="gv_memory.7x7.yaml"),
    "DiscreteCarFlag-v0": RunConfig(env="DiscreteCarFlag-v0"),
}
# A memoryless agent that reaches the T-Maze junction can only guess the side
JUNCTION_GUESS = {"PassiveTMaze-v0": 0.5}


def random_policy(config: RunConfig, episodes: int) -> Dict[str, float]:
    env, _ = make_environment(config)
    successes, returns = [], []
    try:
        for seed in range(10_001, 10_006):
            env.seed(seed)
            env.action_space.seed(seed)
            for _ in range(episodes):
                env.reset()
                done, total, info = False, 0.0, {}
                while not done:
                    _, reward, done, info = env.step(env.action_space.sample())
                    total += float(reward)
                successes.append(episode_success(env, info, total))
                returns.append(total)
    finally:
        env.close()
    return {"success": float(np.mean(successes)), "return": float(np.mean(returns))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("episodes/random_baselines.json")
    )
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    baselines = {}
    for env, config in CONFIGS.items():
        try:
            baselines[env] = random_policy(config, args.episodes)
        except Exception as error:  # an optional provider may be missing
            print(f"Skipped {env}: {error}", flush=True)
            continue
        if env in JUNCTION_GUESS:
            baselines[env]["guess"] = JUNCTION_GUESS[env]
        print(env, baselines[env], flush=True)
    args.output.write_text(json.dumps(baselines, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
