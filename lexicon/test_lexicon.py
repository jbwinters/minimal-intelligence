"""Test withholding, causal forecasts and hypothetical versus observed actions."""

import unittest

import torch

from lexicon.evaluate import LanguageAgent, play, scenarios
from lexicon.models import NO, SPLITS, YES, K, create, logs


class WordTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(48204)
        self.gen = torch.Generator().manual_seed(8900)

    def test_marginals_and_split(self):
        self.assertEqual(len(SPLITS["all"]), 24)
        self.assertEqual(len(SPLITS["novel"]), 4)
        self.assertEqual(len(SPLITS["seen"]), 20)
        for name, pool in SPLITS.items():
            for word in range(K):
                self.assertTrue((pool[:, word].bincount() == len(pool) // K).all(), name)
        self.assertFalse((SPLITS["seen"][:, None] == SPLITS["novel"]).all(-1).any())
        _, truth = scenarios(100, "novel", change=True)
        self.assertTrue((truth[:, 15] != truth[:, 16]).all())

    def test_no_leakage(self):
        batch = logs(self.gen, 8, 8)
        for name in ("mem1x1", "mem2x4", "gru4", "out4"):
            net = create(name)
            pred = net.predict(batch)
            for j in range(8):
                alt = batch.clone()
                alt[:, j:, 2] = YES + NO - alt[:, j:, 2]
                alt[:, j + 1 :, 0] = (alt[:, j + 1 :, 0] + 1) % K
                torch.testing.assert_close(net.predict(alt)[:, : j + 1], pred[:, : j + 1])

    def test_incremental_choices(self):
        n = 7
        seq = logs(self.gen, n, 9)
        for name in ("mem2x4", "gru4", "out4"):
            net = create(name)
            agent = LanguageAgent(net, n)
            for j in range(seq.shape[1]):
                word, action, reply = seq[:, j].T
                hypothetical = seq[:, : j + 1].repeat_interleave(K, 0)
                hypothetical[:, -1, 1] = (torch.arange(K) + K).repeat(n)
                expected = net.predict(hypothetical)[:, -1].reshape(n, K).argmax(1)
                actual = agent.choose(word)
                torch.testing.assert_close(expected, actual)
                probed = agent.choose(torch.arange(K).repeat(n), probe=True).reshape(n, K)
                self.assertTrue(torch.equal(probed[torch.arange(n), word], actual))
                # Force a recorded action even if it differs from the forecast.
                agent.update(word, action - K, reply == YES)

    def test_attention_memory(self):
        net = create("mem4x8")
        self.assertEqual(sum(x.numel() for x in net.parameters()), 585)
        seq = logs(self.gen, 32, 8)
        a = seq[:, 0:1, :2]
        b = seq[:, 1:]
        torch.testing.assert_close(net.retrieve(a, b), net.retrieve(a, b.flip(1)))
        torch.testing.assert_close(net.retrieve(a, b[:, :0]), net.prior.expand(32, 1))

    def test_baseline_boundaries(self):
        words, truth = scenarios(400, "novel")
        # Cross the first query with all four maps to test exact chance.
        words[:, 0] = (torch.arange(len(words)) // K) % K
        rate = play("posterior", (words, truth))
        self.assertEqual(rate["by_trial"][0], 0.25)
        self.assertGreater(rate["last8"], 0.99)
        self.assertGreater(rate["mastery"]["32"], 0.98)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
