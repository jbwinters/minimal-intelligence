"""Regression tests for communication and causal sequence scoring."""

import json
import unittest

import numpy as np
import torch

from meaning.evaluate import Interpreter, bayes, quantize, simulate
from meaning.exact import ROOT, expected, stable_limit
from meaning.lm import ABSENT, LOSS, WIN, Model, logs, worlds


class ConventionTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(85751)
        torch.manual_seed(92571)

    def test_optimal_one_bit(self):
        stable, noisy = json.loads((ROOT / "exact.json").read_text())
        for length in (1, 2, 7, 16, 32):
            for visible in (0.0, 0.02, 0.75, 1.0):
                score = expected(np.array([stable["example"]]), visible=visible, length=length)
                self.assertAlmostEqual(float(score[0]), stable_limit(length, visible))
        for p in stable, noisy:
            self.assertEqual(p["total"], 2**18)
            self.assertEqual(p["stateless"], 0.5)
            self.assertAlmostEqual(
                p["best"], expected(np.array([p["example"]]), flip=p["flip"], noise=p["noise"])[0]
            )

    def test_stable_bayes_and_chance(self):
        data = worlds(self.gen, (8192, 16), 0, 0)
        wins = bayes(data, 0.0, 0.0)
        self.assertAlmostEqual(wins.double().mean().item(), stable_limit(16, 0.75), delta=0.01)
        # Once there is feedback from a visible trial, every later
        # visible trial must be correct under the stable model.
        seen = data[1].long().cumsum(1) >= 2
        self.assertTrue(wins[data[1] & seen].all())
        blank = simulate(Model(3), data, reset=True)
        self.assertAlmostEqual(blank.double().mean().item(), 0.5, delta=0.01)

    def test_hidden_state_and_quantization(self):
        net = Model(4)
        self.assertEqual(net.count(), 157)
        x = logs(self.gen, (16, 10), 0.05, 0.1)
        actor = Interpreter(net, len(x))
        for j in range(0, x.shape[1], 2):
            _, before = net(x[:, : j + 1])
            actor.decide(x[:, j] != ABSENT)
            indices = x[:, j] * len(x) + torch.arange(len(x))
            torch.testing.assert_close(actor.buffer[:, indices], before)
            actor.observe(x[:, j], x[:, j + 1] == WIN)
            torch.testing.assert_close(actor.h, net(x[:, : j + 2])[1])
        for bits in (1, 2, 4, 8):
            a = quantize(torch.linspace(-1.2, 1.2, 1000), bits)
            self.assertEqual(len(torch.unique(a)), 2**bits)
            self.assertTrue(torch.equal(a, quantize(a, bits)))

    def test_no_information_update(self):
        net = Model(2)
        agent = Interpreter(net, 3)
        original = agent.h.clone()
        chosen = agent.decide(torch.tensor([False] * 3))
        self.assertTrue((chosen == ABSENT).all())
        agent.observe(chosen, torch.tensor([True, False, True]), torch.tensor([False] * 3))
        self.assertTrue(torch.equal(original, agent.h))
        self.assertEqual(LOSS, WIN + 1)


if __name__ == "__main__":
    unittest.main()
