import json
import unittest
from random import Random

import numpy as np

from motion.game import META, game, pack, run, size
from motion.paired import matched_bank
from motion.reference import Stream, episode, move
from motion.terrain import FAMILIES, load, terrain
from motion.walk import ROOT, simulate
from motion.walk import pack as pack_graph


class LocalPolicy(unittest.TestCase):
    def test_invalid_buffers_are_rejected_before_rollout(self):
        world = pack([game(291)])
        weights = np.zeros(size(1))
        for batch in (world[:, :1], world[:, :, ::-1], world.astype(np.int64)):
            with self.assertRaisesRegex(ValueError, "worlds"):
                run(weights, 1, batch)
        with self.assertRaisesRegex(ValueError, "parameter shape"):
            run(weights.reshape(1, -1, 1), 1, world)

    def test_policy_reference(self):
        for k, s in FAMILIES:
            room = terrain(k, s, 101)
            layout = pack_graph(room, 1323)
            n, start, direction, seed = layout[:4]
            for b in range(5):
                par = load(b, 0)["weights"]
                result, path = simulate(par, b, layout, budget=4, trace=True)
                visits = {start: 0}
                marks = [0] * n
                stream = Stream(seed)
                heading = direction
                self.assertEqual(start, path[0])
                for t, (pos, target) in enumerate(zip(path, path[1:]), 1):
                    adj = layout[4 + 4 * pos : 8 + 4 * pos]
                    neighbor = [adj[(heading + j) % 4] for j in range(4)]
                    near = [marks[x] if x >= 0 else None for x in neighbor]
                    turn, marks[pos] = move(par, b, marks[pos], near, stream)
                    self.assertEqual(neighbor[turn], target)
                    heading = (heading + turn) % 4
                    visits.setdefault(target, t)
                self.assertAlmostEqual(
                    result[0, 0, 0],
                    (len(visits) - 1 - 0.5 * sum(visits.values()) / (4 * n)) / (n - 1),
                )
                self.assertAlmostEqual(result[0, 0, 6], (len(visits) - 1) / (n - 1))
                self.assertEqual(len(visits) == n, result[0, 0, 7])
                self.assertEqual(len(path) - 1, result[0, 0, 9])

    def test_full_agent_matches_reference(self):
        for seed in range(10):
            par = json.loads((ROOT / "weights" / f"actor-2-{seed}.json").read_text())["best"][
                "weights"
            ]
            for trial in range(4):
                env = game(
                    15700040 + trial,
                    side=11,
                    count=2 ** (1 + trial % 3),
                    noise=0.05 if trial == 3 else 0.0,
                )
                cases = pack([env])
                for control in ("normal", "silence", "stale", "forget", "invert"):
                    score, result, paths = run(par, 2, cases, control=control, trace=True)
                    reference = episode(par, 2, env, control)
                    for i, (stats, path, _) in enumerate(reference):
                        self.assertEqual(stats, result[0, 0, i].tolist())
                        self.assertEqual(path, paths[i].tolist())
                    hits = sum(d[0][0] for d in reference)
                    rate = sum(d[0][0] * (1 - d[0][2] / (8 * 11**2)) for d in reference)
                    self.assertAlmostEqual(
                        float(score[0, 0]), 0.12 * hits + 0.35 * (hits == 5) + 0.01 * rate
                    )

    def test_random_agents(self):
        for b in range(5):
            for trial in range(6):
                rng = Random(100 * b + trial)
                par = [rng.uniform(-6, 6) for _ in range(size(b))]
                env = game(1590000 + trial, side=7, count=4, width=12)
                _, result, paths = run(par, b, pack([env]), trace=True)
                for i, (stats, path, _) in enumerate(episode(par, b, env)):
                    self.assertEqual(stats, result[0, 0, i].tolist())
                    self.assertEqual(path, paths[i].tolist())

    def test_matched_arms(self):
        banks = matched_bank(15512542, 27)
        dense = banks["many"]
        for arm, mat in banks.items():
            self.assertTrue(np.array_equal(dense[:, :, :5], mat[:, :, :5]))
            self.assertTrue(np.array_equal(dense[:, :, 6:META], mat[:, :, 6:META]))
            self.assertTrue(
                np.array_equal(
                    dense[:, :, META:].reshape(27, 4, -1, 5)[:, :, :, :4],
                    mat[:, :, META:].reshape(27, 4, -1, 5)[:, :, :, :4],
                )
            )
            for i, rooms in enumerate(mat):
                k = dict(many=8, few=2, mixed=(2, 4, 8)[i // 3 % 3])[arm]
                for room in rooms:
                    self.assertEqual(int(room[5]), k)
                    self.assertEqual(sum(room[META + 4 :: 5] >= 0), k)
                    for idx in room[6:8]:
                        self.assertGreaterEqual(room[META + 4 + 5 * idx], 0)

    def test_hidden_rule_precontact(self):
        for seed in [0, 4, 7, 9]:
            par = json.loads((ROOT / "weights" / f"actor-2-{seed}.json").read_text())["best"][
                "weights"
            ]
            for i in range(20):
                env = game(15512200 + i)
                _, result, paths = run(par, 2, pack([env]), trace=True)
                # Both branches receive identical inputs until the first press.
                self.assertEqual(result[0, 0, 2, 4], result[0, 0, 3, 4])
                same, changed = paths[2:4]
                cut = min(len(same), len(changed))
                for j in range(1, cut):
                    if same[j, 0] == same[j - 1, 0]:
                        cut = j
                        break
                self.assertTrue(np.array_equal(same[:cut], changed[:cut]))


if __name__ == "__main__":
    unittest.main()
