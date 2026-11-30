"""Memory reads recorded for the episode viewer match what KNNAttention computes."""

import unittest

import torch
import torch.nn.functional as F

from dtqn.networks.knn_memory import KNNAttention, KNNMemory, MemoryConfig
from utils.episode_export import RetrievalRecorder, memory_frame, memory_steps

EMBED, HEADS = 16, 4


class MemoryStepTests(unittest.TestCase):
    def test_memory_is_empty_while_the_context_holds_every_step(self) -> None:
        self.assertEqual(memory_steps(timestep=3, context=4, size=8), [])
        self.assertEqual(memory_steps(timestep=4, context=4, size=8), [0])

    def test_memory_keeps_the_newest_steps_out_of_context(self) -> None:
        self.assertEqual(memory_steps(timestep=12, context=2, size=4), [7, 8, 9, 10])

    def test_slots_follow_the_fifo_write_order(self) -> None:
        frame = memory_frame(None, timestep=12, context=2, size=4, top_k=2)
        self.assertEqual(
            [(entry["slot"], entry["step"]) for entry in frame["entries"]],
            [(3, 7), (0, 8), (1, 9), (2, 10)],
        )


class RecorderTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        config = MemoryConfig(size=6, top_k=3)
        self.attention = KNNAttention(EMBED, HEADS, config=config).eval()
        self.memory = KNNMemory(
            size=config.size, num_heads=HEADS, head_dim=EMBED // HEADS
        )
        self.memory.reset(1)
        self.mask = torch.zeros(1, 1)

    def test_no_read_with_an_empty_memory(self) -> None:
        recorder = RetrievalRecorder(self.attention)
        self.attention(torch.randn(1, 1, EMBED), self.mask, self.memory)
        self.assertIsNone(recorder.latest)
        recorder.close()

    def test_recorded_neighbours_match_the_memory_search(self) -> None:
        stored = 4
        keys = torch.randn(1, stored, HEADS, EMBED // HEADS)
        self.memory.add(keys, torch.randn_like(keys))
        recorder = RetrievalRecorder(self.attention)
        x = torch.randn(1, 1, EMBED)
        self.attention(x, self.mask, self.memory)
        recorder.close()
        query = self.attention.project(x)[0][0, -1]
        similarity = torch.einsum(
            "hd,mhd->hm", F.normalize(query, dim=-1), F.normalize(keys[0], dim=-1)
        )
        expected = similarity.topk(3, dim=-1).indices
        reads = recorder.latest
        assert reads is not None
        for head, read in enumerate(reads):
            self.assertEqual(read["slots"], expected[head].tolist())
            self.assertAlmostEqual(sum(read["weight"]), 1.0, places=5)
            self.assertTrue(0.0 < read["gate"] < 1.0)
        frame = memory_frame(reads, timestep=stored + 2, context=2, size=6, top_k=3)
        stored_steps = {entry["step"] for entry in frame["entries"]}
        for head in frame["heads"]:
            self.assertTrue({hit["step"] for hit in head["neighbors"]} <= stored_steps)


if __name__ == "__main__":
    unittest.main()
