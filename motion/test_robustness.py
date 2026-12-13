import unittest

import numpy as np
import torch

from binary.contact import pack, room, tasks
from binary.search import ROOT as BIN
from motion.robustness import modify, repeated
from motion.tiny import decode, encode


class RobustnessTests(unittest.TestCase):
    def test_payload(self):
        for b, n, length in [(0, 14, 8), (1, 17, 10), (2, 22, 15)]:
            blob = (BIN / f"compact-{n}.bin").read_bytes()
            self.assertEqual(len(blob), length)
            self.assertEqual(encode(b), blob)
            k, w, a = decode(blob)
            self.assertEqual((k, len(w), len(a)), (b, n - 6, 6))
            with self.assertRaises(ValueError):
                decode(blob[:-1])

    def test_schedule(self):
        fixed = tasks(24, 64, 4, False, 193847)
        for step in (8, 16):
            test = repeated(fixed, step, 37449)
            self.assertTrue(torch.equal(test.query, fixed.query))
            self.assertTrue(torch.equal(test.dictionary[:, 0], fixed.dictionary[:, 0]))
            for j in range(1, 64):
                changed = test.dictionary[:, j] != test.dictionary[:, j - 1]
                self.assertTrue(bool(changed.all()) if j % step == 0 else not bool(changed.any()))

    def test_which_pixels(self):
        fixed = tasks(24, 64, 4, False, 193847)
        cases = [room(fixed, i, 3, 25830000) for i in range(24)]
        masks = np.random.default_rng(1345).integers(0, 65536, size=(2, 24, 4))
        actual = modify(pack(cases), masks)
        for i, c in enumerate(cases):
            images = list(c.images)
            for side in range(2):
                where = np.argsort(np.argsort(c.rooms[side].buttons))
                images[side] = tuple(np.array(images[side]) ^ masks[side, i, where])
            c.images = tuple(images)
        np.testing.assert_array_equal(actual, pack(cases))


if __name__ == "__main__":
    unittest.main()
