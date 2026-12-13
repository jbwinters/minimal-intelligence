import unittest

import torch

from phrases.evaluate import Context, play, scenarios
from phrases.models import SPLITS, VOCAB, WRITERS, create, logs, symbol


class CompositionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        self.events = logs(torch.Generator().manual_seed(816), 24, 9)

    def test_coverage(self):
        for split, n in [("novel", 8), ("train", 40), ("all", 48)]:
            x = SPLITS[split]
            self.assertEqual(len(x.unique(dim=0)), n)
            for col in x.T:
                self.assertTrue((col.bincount() == n // 8).all())
        world = scenarios(480, "novel")
        self.assertFalse(world["held"].gather(1, world["prompts"]).any())
        for row in world["prompts"]:
            self.assertEqual(len((row // 4).unique()), 2)
            self.assertEqual(len((row % 4).unique()), 4)
        self.assertTrue(torch.equal(world["held"].sum(1), torch.full((480,), 2)))

    @torch.inference_mode()
    def test_prediction(self):
        examples = self.events
        n, t = examples[0].shape
        for name in WRITERS:
            net = create(name)
            predicted = net.forecasts(examples)
            context = Context(net, n)
            for j in range(t):
                w, a, y = [x[:, j] for x in examples]
                expected = torch.ones(n)
                for state, word, action in zip(context.state, net.parts(w), net.parts(a)):
                    expected *= state[torch.arange(n), word, action].sigmoid()
                torch.testing.assert_close(expected, predicted[:, j])
                context.observe(w, a, y)
        for name in ("opaque8", "parts8"):
            net = create(name)
            events = symbol(*examples)
            pred, _ = net(torch.cat([torch.full((n, 1), VOCAB), events], 1))
            ctx = Context(net, n)
            for j in range(t):
                torch.testing.assert_close(pred[:, j], ctx.out[:, 0], atol=2e-5, rtol=1e-5)
                ctx.observe(*[x[:, j] for x in examples])

    def test_posterior(self):
        world = scenarios(480, "novel")
        row = play("posterior", world)
        self.assertGreater(row["probes"][48]["both"], 0.95)
        first = play("first", world)
        self.assertAlmostEqual(first["probes"][48]["withheld"], 0.125, delta=0.05)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
