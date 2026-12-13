"""Independent tests of state-transition search and the exact learning curve."""

import unittest

import numpy as np
import torch

from binary.change import revise
from binary.evaluate import Boolean, expected, selection
from binary.repair import Reset
from binary.search import gates, search
from lexicon.cooperate import play, sessions


class BinaryTests(unittest.TestCase):
    def test_packed_search_matches_scalar(self):
        data = revise(sessions(48, 20), 6120)
        rng = np.random.default_rng(981)
        ids = np.append(rng.integers(1 << 17, size=96), [x["code"] for x in selection()])
        scores = search(data, ids)
        for code, score in zip(ids, scores):
            _, matrix = play(int(code), data, factory=Boolean)
            self.assertEqual(matrix.sum().item(), score)

    def test_one_gate(self):
        chosen = selection()[0]
        w = chosen["gate"]
        for j, b in enumerate(chosen["transition"]):
            c, r, correct, previous = [(j >> i) & 1 for i in range(4)]
            value = sum(x * y for x, y in zip([1, c, r, correct, previous], w))
            self.assertEqual(int(value > 0), b)
            self.assertEqual(b, int(previous and not (c and not r and correct)))
        self.assertEqual(len(gates(4)), chosen["functions"])

    def test_closed_form(self):
        n, t, k = 4096, 4, 4
        data = sessions(4128, t)
        # Every possible four-query string occurs exactly 16 times.
        import itertools
        from dataclasses import replace

        q = torch.tensor(list(itertools.product(range(k), repeat=t))).repeat(16, 1)
        maps = torch.arange(k).expand(n, t, k)
        data = replace(data, query=q, observed=q, dictionary=maps, present=data.present[:n])
        result, _ = play(selection()[0]["code"], data, factory=Boolean)
        np.testing.assert_allclose(result["by_trial"], expected(k, t), atol=1e-12)

    def test_two_reset_implementations(self):
        rule = selection()[0]["code"]
        data = revise(sessions(96, 48), 8509)
        noise = torch.rand(96, 48, generator=torch.Generator().manual_seed(1992)) < 0.08
        played = [
            play((rule, method), data, feedback_noise=noise, factory=Reset)[1]
            for method in ("pool", "flags")
        ]
        self.assertTrue(torch.equal(*played))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
