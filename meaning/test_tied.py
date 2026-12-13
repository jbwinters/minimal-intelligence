"""Check the representation and scoring interface independently of training."""

import math
import unittest

import numpy as np
import torch

from meaning.exact import expected, stable_limit
from meaning.lm import WIN, logs
from meaning.threshold import as_table
from meaning.tied import Scalar
from meaning.tied_scores import policy, reference
from meaning.tokenize import combine


class TiedTests(unittest.TestCase):
    def test_count_and_cell(self):
        torch.manual_seed(512)
        for arm, count in zip(("unit", "learned", "bias", "last", "stream"), (6, 7, 13, 6, 6)):
            net = Scalar(arm)
            self.assertEqual(net.count(), count)
            x = torch.tensor([[0, 2, 1, 4, 3]])
            out, state = net(x)
            h = 0.0
            e = net.cell.weight_ih_l0[0].detach()
            for i, t in enumerate(x[0]):
                h = math.tanh(float(e[t]) + h * float(net.cell.weight_hh_l0.detach()[0, 0]))
                torch.testing.assert_close(out[0, i], e * h + net.bias)
            self.assertAlmostEqual(h, state.item(), places=6)

    def test_random_logs(self):
        x = logs(torch.Generator().manual_seed(121), (10, 16), 0.0, 0.0)
        y = combine(x[:, ::2], x[:, 1::2] == WIN)
        net = Scalar("unit")
        with torch.no_grad():
            net.cell.weight_ih_l0.zero_()
        self.assertEqual(y.shape, (10, 16))
        self.assertAlmostEqual(net.nll(x).item(), math.log(6), places=5)
        ref = reference()
        self.assertAlmostEqual(ref["marginal"] - ref["ideal"], 2 * (ref["decisions"] - 0.5))

    def test_explicit_solution(self):
        # A constructive solution. The magnitudes of the first four inputs
        # exceed the magnitude of the recurrent contribution after rounding.
        net = Scalar("unit")
        with torch.no_grad():
            net.cell.weight_ih_l0.copy_(torch.tensor([[2.0, -2.0, -2.0, 2.0, 0.0, 0.0]]))
            code = as_table(net, policy)
        self.assertAlmostEqual(expected(np.array([code]))[0], stable_limit(16, 0.75))


if __name__ == "__main__":
    unittest.main()
