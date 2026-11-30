"""Replay evaluation episodes from a model bundle and record what the kNN memory does.

Training and evaluation logs hold observations only. This rollout reloads a
policy, replays greedy episodes with the evaluation seed and, for DTQN-kNN,
records at every decision which past steps the external memory holds, the top-k
neighbours each head retrieves, their read weights and the gate. The result is a
viewer export (see utils/episode_viewer.py).
"""

import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
import torch.nn.functional as F

from utils.episode_viewer import episodes_from_events
from utils.experiment import episode_success, load_policy, seed_evaluation
from utils.trajectories import world_state

NO_MEMORY_NOTE = "This model has no external kNN memory."


class RetrievalRecorder:
    """Forward hook on KNNAttention that keeps the read of the newest query."""

    def __init__(self, attention: Any) -> None:
        self.attention = attention
        self.latest: Optional[List[Dict[str, Any]]] = None
        self.handle = attention.register_forward_hook(self._hook)

    def close(self) -> None:
        self.handle.remove()

    @torch.no_grad()
    def _hook(self, module: Any, inputs: Any, output: Any) -> None:
        x, _, memory = inputs
        self.latest = None
        if not module.config.gate or memory is None or memory.is_empty:
            return
        # Recompute what KNNMemory.search and KNNAttention.forward use for the
        # decision query (the newest position), batch element 0
        query = module.project(x)[0][0, -1]  # heads x head_dim
        count = int(memory.count[0])
        keys = memory.keys[0, :count]  # count x heads x head_dim
        similarity = torch.einsum(
            "hd,mhd->hm", F.normalize(query, dim=-1), F.normalize(keys, dim=-1)
        )
        k = min(module.config.top_k, count)
        top_similarity, top_slot = similarity.topk(k, dim=-1)
        scale = 1.0 / math.sqrt(module.head_dim)
        heads = torch.arange(query.shape[0], device=query.device)
        neighbour_keys = keys[top_slot, heads[:, None]]  # heads x k x head_dim
        scores = torch.einsum("hd,hkd->hk", query * scale, neighbour_keys)
        weights = F.softmax(scores, dim=-1)
        gate = torch.sigmoid(module.gate_bias)
        self.latest = [
            {
                "head": head,
                "gate": float(gate[head]),
                "slots": top_slot[head].tolist(),
                "similarity": top_similarity[head].tolist(),
                "weight": weights[head].tolist(),
            }
            for head in range(query.shape[0])
        ]


def memory_steps(timestep: int, context: int, size: int) -> List[int]:
    """Episode steps held in external memory when acting at `timestep`.

    A step enters memory once it leaves the local context, so at step T memory
    holds steps up to T - context, at most `size` of them (FIFO).
    """
    newest = timestep - context
    return list(range(max(0, newest - size + 1), newest + 1))


def memory_frame(
    reads: Optional[List[Dict[str, Any]]],
    timestep: int,
    context: int,
    size: int,
    top_k: int,
) -> Dict[str, Any]:
    steps = memory_steps(timestep, context, size)
    # Entries are written in step order starting at slot 0 each episode
    slot_step = {step % size: step for step in steps}
    heads = []
    for read in reads or []:
        neighbours = [
            {
                "step": slot_step[slot],
                "slot": slot,
                "similarity": similarity,
                "weight": weight,
            }
            for slot, similarity, weight in zip(
                read["slots"], read["similarity"], read["weight"]
            )
        ]
        heads.append(
            {"head": read["head"], "gate": read["gate"], "neighbors": neighbours}
        )
    return {
        "capacity": size,
        "top_k": top_k,
        "entries": [{"slot": step % size, "step": step} for step in steps],
        "heads": heads,
    }


def compact_frame(frame: Dict[str, Any], adapter: str) -> None:
    """Drop what the viewer derives, so long episodes stay small.

    Memory entries and context steps follow from the step number, the context
    length and the memory size; Car Flag repeats its constants in every frame.
    """
    frame.pop("context_steps", None)
    memory = frame.get("memory")
    if memory:
        memory.pop("entries", None)
        for head in memory["heads"]:
            head["gate"] = round(head["gate"], 4)
            for hit in head["neighbors"]:
                hit["similarity"] = round(hit["similarity"], 4)
                hit["weight"] = round(hit["weight"], 4)
    if "q_values" in frame:
        frame["q_values"] = [round(value, 4) for value in frame["q_values"]]
    if adapter == "CarFlag":
        state = frame["world_state"]
        frame["world_state"] = {"adapter": state["adapter"], "state": state["state"]}


def rollout_events(
    agent: Any,
    env: Any,
    episode_ids: List[int],
    captured: List[Dict[int, Dict[str, Any]]],
    recorder: Optional[RetrievalRecorder],
    q_values: Dict[str, Any],
    memory: Optional[Dict[str, int]],
) -> Iterator[Dict[str, Any]]:
    """Greedy episodes in the same order and RNG use as utils.experiment.evaluate_episodes."""
    last = max(episode_ids)
    for episode in range(last + 1):
        frames: Dict[int, Dict[str, Any]] = {}
        observation = env.reset()
        agent.context_reset(observation)
        yield {
            "event": "episode_start",
            "phase": "eval",
            "episode": episode,
            "observation": observation,
            "world_state": world_state(env),
        }
        done, length, reward_sum, info = False, 0, 0.0, {}
        while not done:
            timestep = length
            action = int(agent.get_action(epsilon=0.0))
            frame: Dict[str, Any] = {}
            if q_values.get("latest") is not None:
                frame["q_values"] = q_values["latest"]
            if memory is not None:
                frame["memory"] = memory_frame(
                    recorder.latest if recorder else None,
                    timestep,
                    memory["context"],
                    memory["size"],
                    memory["top_k"],
                )
            frames[timestep] = frame
            before = observation.copy() if hasattr(observation, "copy") else observation
            observation, reward, done, info = env.step(action)
            truncated = bool(info.get("TimeLimit.truncated", False))
            agent.observe(observation, action, reward, bool(done and not truncated))
            length += 1
            reward_sum += float(reward)
            yield {
                "event": "step",
                "phase": "eval",
                "episode": episode,
                "episode_step": length,
                "observation": before,
                "next_observation": observation,
                "action": action,
                "reward": reward,
                "epsilon": 0.0,
                "terminated": bool(done and not truncated),
                "truncated": truncated,
                "info": info,
                "world_state": world_state(env),
            }
        captured.append(frames)
        yield {
            "event": "episode_end",
            "phase": "eval",
            "episode": episode,
            "episode_return": reward_sum,
            "success": episode_success(env, info, reward_sum),
            "complete": True,
            "completion_reason": "time_limit" if truncated else "terminated",
        }


def export_rollout(
    model_path: Path, episode_ids: List[int], seed: Optional[int], device: str = "cpu"
) -> Dict[str, Any]:
    """Viewer export of greedy evaluation episodes, with memory reads for DTQN-kNN."""
    agent, env, metadata = load_policy(model_path, device)
    requested = metadata["requested"]
    eval_seed = int(requested.get("eval_seed", 10_000) if seed is None else seed)
    network = agent.policy_network
    knn = getattr(network, "knn_block", None)
    recorder = RetrievalRecorder(knn.attention) if knn is not None else None
    memory = (
        {
            "context": int(requested["context"]),
            "size": int(requested["memory_size"]),
            "top_k": int(requested["memory_top_k"]),
        }
        if recorder is not None
        else None
    )
    q_values: Dict[str, Any] = {"latest": None}

    def keep_q(output: Any) -> Any:
        values = output[0] if isinstance(output, tuple) else output
        q_values["latest"] = values[0, -1].tolist()
        return output

    handle = network.register_forward_hook(
        lambda module, inputs, output: keep_q(output)
    )
    acting_forward = getattr(agent, "_acting_forward", None)
    if acting_forward is not None:
        # DTQN-kNN acts through forward_with_memory, which skips module hooks
        agent._acting_forward = lambda: keep_q(acting_forward())
    captured: List[Dict[int, Dict[str, Any]]] = []
    try:
        seed_evaluation(agent, env, eval_seed)
        with torch.no_grad():
            episodes = episodes_from_events(
                rollout_events(
                    agent, env, episode_ids, captured, recorder, q_values, memory
                ),
                episode_ids,
                "eval",
                int(requested["context"]),
            )
    finally:
        handle.remove()
        if recorder is not None:
            recorder.close()
        env.close()
    for episode in episodes:
        frames = captured[episode["id"]]
        for index, frame in enumerate(episode["frames"]):
            frame.update(frames.get(index, {}))
            compact_frame(frame, episode["adapter"])
        episode["memory_available"] = memory is not None
        episode["memory_note"] = (
            "Recorded by replaying the saved policy with the evaluation seed."
            if memory is not None
            else NO_MEMORY_NOTE
        )
    return {
        "schema_version": 1,
        "source": "checkpoint_rollout",
        "model_path": str(model_path),
        "seed": eval_seed,
        "parameters": requested,
        "note": f"Greedy evaluation episodes replayed from {model_path.name} with seed {eval_seed}.",
        "episodes": episodes,
    }
