import unittest

import numpy as np
import torch

from meaning.exact import expected, stable_limit
from meaning.lm import WIN, logs
from meaning.threshold import as_table
from meaning.tokenize import SEEDS, agent, combine, load, model


class EventTests(unittest.TestCase):
    @torch.inference_mode()
    def test_rounded_tables(self):
        ids = np.array([as_table(load("joint", 1, s)) for s in SEEDS])
        self.assertEqual(len(np.unique(ids)), 4)
        np.testing.assert_allclose(expected(ids), stable_limit(16, 0.75), atol=1e-10)

    @torch.inference_mode()
    def test_online_prefix(self):
        net = model("joint", 3)
        events = logs(torch.Generator().manual_seed(1542), (32, 16), 0.05, 0.10)
        ids = combine(events[:, ::2], events[:, 1::2] == WIN)
        player = agent(net, 32, None)
        for j in range(16):
            rel = events[:, 2 * j]
            guess = player.decide(rel != 2)
            pred = net.out.bias.expand(32, -1) if not j else net(ids[:, :j])[0][:, -1, :]
            margin = (pred[:, 2] - pred[:, 3]) > (pred[:, 0] - pred[:, 1])
            self.assertTrue((guess == torch.where(rel == 2, 2, margin.long())).all())
            player.observe(rel, events[:, 2 * j + 1] == WIN)
            torch.testing.assert_close(player.h, net(ids[:, : j + 1])[1])


if __name__ == "__main__":
    unittest.main()
