import unittest

import numpy as np

from motion.density import bank
from motion.game import game, pack, run
from motion.paired import matched_bank
from motion.scale import read
from motion.smaller import Restricted
from motion.walk import dim


class FollowUpTests(unittest.TestCase):
    def test_identical_physics_for_distinct_pictures(self):
        layouts = pack(game(22860000 + i, 11, 8) for i in range(32))
        par = [read(2, s)["weights"] for s in range(10)]
        old = run(par, 2, layouts, detail=True)
        same = run(par, 2, layouts, detail=True, copies=True)
        for u, v in zip(old, same):
            np.testing.assert_array_equal(u, v)

    def test_capacity_and_copies(self):
        sample = matched_bank(22870000, 18)
        allowance = bank("allowance", 22870000, 18)
        copies = bank("copies", 22870000, 18)
        self.assertTrue((allowance[:, :, 5] == 8).all())
        self.assertTrue((copies[:, :, 5] == 8).all())
        allowance[:, :, 5] = 2
        np.testing.assert_array_equal(allowance, sample["few"])
        for modified, old in zip(copies, sample["many"]):
            for room, prior in zip(modified, old):
                np.testing.assert_array_equal(room[:9], prior[:9])
                np.testing.assert_array_equal(
                    room[9:].reshape(-1, 5)[:, :4], prior[9:].reshape(-1, 5)[:, :4]
                )
                a = room[13::5]
                distinct, counts = np.unique(a[a >= 0], return_counts=True)
                np.testing.assert_array_equal(counts, [4, 4])
                np.testing.assert_array_equal(distinct, sorted(prior[13 + 5 * prior[6:8]]))

    def test_restricted_wiring(self):
        for b in (0, 1, 2):
            x = np.arange(1, Restricted.count(b) + 1)
            expanded = Restricted.expand(b, x)[0]
            self.assertEqual(len(x) + 6, [14, 17, 22][b])
            self.assertEqual(expanded[:4].tolist(), [1, 0, 2, 0])
            self.assertTrue((expanded[4 : 4 + 4 * b] == 0).all())
            self.assertEqual(expanded[4 + 4 * b : dim(b)].tolist(), x[2:-6].tolist())
            self.assertEqual(expanded[-8:].tolist(), [x[-2], 0, 0, x[-1], 1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
