"""Checks that language and physical rollouts communicate only via public events."""

import unittest

import numpy as np
import torch

from lexicon.cooperate import play, sessions
from lexicon.embodied import batch, task
from lexicon.models import YES, K, logs
from lexicon.revise import Age, Pair, generate
from motion.reference import replay, update
from motion.scale import read


class TeamTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(66158)
        self.rng = torch.Generator().manual_seed(95112)

    @torch.inference_mode()
    def test_logged_vs_interactive(self):
        seq = logs(self.rng, 24, 9)
        stationary = generate(torch.Generator().manual_seed(95112), self.rng, False, 24, 9)
        self.assertTrue(torch.equal(seq, stationary))
        for adaptive in (True, False):
            net = Pair(adaptive)
            pred = net.predict(seq)
            h = net.start(len(seq), K)
            for j in range(seq.shape[1]):
                w, a, y = seq[:, j].T
                torch.testing.assert_close(h[torch.arange(len(seq)), w, a - K], pred[:, j])
                h = net.update(h, w, a - K, y == YES)
        memory = Age()
        pred = memory.predict(seq)
        for j in range(seq.shape[1]):
            actual = memory.retrieve(seq[:, j : j + 1, :2], seq[:, :j]).flatten()
            torch.testing.assert_close(actual, pred[:, j])

    def test_private_order_does_not_enter_agents(self):
        data = sessions(48, 16)
        old = data.dictionary.clone()
        net = Pair(True)
        trace = []
        play(net, data, trace=trace)
        # Swap only what the evaluator sees. Both decisions before the
        # first bit of feedback must be unaffected.
        data.dictionary = (data.dictionary + 1) % 4
        alt = []
        play(net, data, trace=alt)
        for key in ("query", "symbol", "choice"):
            self.assertEqual(trace[0][key], alt[0][key])
        data.dictionary = old
        _, scores = play(net, data, "neither")
        self.assertTrue(
            torch.equal(scores, (old.gather(2, data.query[:, :, None])[:, :, 0] == 0).double())
        )

    def test_all_possible_physical_choices(self):
        p = read(2, 4)["weights"]
        data = sessions(24, 4)
        for j in range(4):
            worlds = [task(i, j, x, 4, n=24, base=20910000) for i, x in enumerate(data.query[:, j])]
            if j % 2:
                for env in worlds:
                    # Receiver images need not agree with the sender's.
                    private = tuple(65535 - v for v in env.images[1])
                    env.images = (env.images[0], private, *env.images[2:])
            order = data.dictionary[:, j].numpy()
            observed, present, detail = batch(worlds, order, p, 2)
            for team, env in enumerate(worlds):
                report = replay(p, 2, env, 0)[0]
                self.assertEqual(bool(present[team]), report[0] and report[-1] >= 0)
                if present[team]:
                    self.assertEqual(env.images[0][observed[team]], report[-1])
                for choice, index in enumerate(np.argsort(order[team])):
                    packet = env.images[1][index]
                    memory = update(p, 2, -1, packet, 16, 0)
                    check = replay(p, 2, env, 1, memory=memory, one=True)[0]
                    self.assertEqual(check[:4], detail[team, choice].tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
