"""Audit the no-lesson encounter and the pooled search kernel."""

import unittest

import numpy as np
import torch

from binary.contact import Team, room, tasks
from binary.pool import Gate, evaluate, selected
from lexicon.cooperate import play
from motion.game import pack
from motion.reference import replay


class ContactTests(unittest.TestCase):
    def test_search_kernel(self):
        data = tasks(48, 16, 4, True, 101)
        spec = selected()
        for n in range(32):
            case = [1] + [(n >> i) & 1 for i in range(5)]
            truth = sum(x * y for x, y in zip(spec["weights"], case)) > 0
            self.assertEqual(truth, (spec["code"] >> n) & 1)
        _, pay = play(spec, data, factory=Gate)
        check = pay.view(48, 2, 8).sum((0, 2)).numpy()
        np.testing.assert_array_equal(evaluate(data, [spec["code"]])[0], check)

    def test_motor_and_private_catalogue(self):
        data = tasks(24, 10, 4, True, 901234)
        team = Team(24, 4, 2, seed=4)
        lists = [[-1] * 4 for _ in range(24)]
        senders = [[] for _ in range(24)]
        for j in range(10):
            rooms = [room(data, i, j, 21870000) for i in range(24)]
            step = team.step(
                pack(rooms), data.randomizer[:, j], torch.zeros(24, dtype=torch.bool), record=True
            )
            for i, env in enumerate(rooms):
                scout = replay(team.params, 2, env, 0)[0]
                self.assertEqual(step["speaker"][i].tolist(), scout)
                if not step["present"][i]:
                    continue
                if scout[-1] not in senders[i]:
                    senders[i].append(scout[-1])
                self.assertEqual(int(step["query"][i]), senders[i].index(scout[-1]))
                want = int(step["choice"][i])
                result = replay(team.params, 2, env, 1, one=True, catalogue=lists[i], wanted=want)[
                    0
                ]
                self.assertEqual(lists[i], team.other[i].tolist())
                self.assertEqual(result, step["listener"][i].tolist())

    def test_catalogue_starts_empty(self):
        data = tasks(24, 8, 4, True, 2033)
        team = Team(24, 4, 2, seed=4)
        self.assertTrue((team.inventory == -1).all() and (team.other == -1).all())
        layouts = pack(room(data, i, 0, 21880000) for i in range(24))
        report = team.step(layouts, data.randomizer[:, 0], torch.zeros(24, dtype=torch.bool), True)
        self.assertTrue((report["sent"] == 0).all() and (report["choice"] == 0).all())
        # A successful scout stores only one pattern. A receiver attempting
        # the first slot can know just one picture before its first press.
        self.assertTrue((team.inventory[:, 1:] == -1).all())
        first = report["listener"][:, 3] > 0
        self.assertTrue((team.other[first, 1:] == -1).all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
