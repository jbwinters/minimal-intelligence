import unittest
from itertools import product

import numpy as np
import torch

from binary.compress import convert, decode, encode, features
from binary.contact import room, tasks, visit
from binary.pool import selected as communication
from binary.search import ROOT
from binary.sensors import lookup
from motion.game import pack, size
from motion.reference import replay
from motion.scale import read, selected
from motion.tiny import decode as decode_compact
from motion.walk import dim


class PackedAgentTests(unittest.TestCase):
    def test_file_integrity_and_all_thresholds(self):
        files = list(ROOT.glob("agent-*.bin"))
        self.assertEqual(len(files), 10)
        for b in (0, 1, 2):
            reduced = convert(b)
            original = np.array(read(b, selected(b))["weights"])
            for path in files:
                blob = path.read_bytes()
                mark, q, w = decode(blob)
                if mark != b:
                    continue
                width = blob[0] >> 4
                self.assertEqual(blob, encode(b, width, reduced))
                self.assertEqual(len(q), size(b))
                self.assertEqual(w, communication()["weights"])
                slots = [
                    (
                        4 + 5 * b + i * (1 + b),
                        np.array([[8, *m] for m in product((0, 8), repeat=b)]),
                    )
                    for i in range(b)
                ]
                slots.append((dim(b), features(b, True)))
                slots.extend((len(q) - i, features(b, False)) for i in (8, 4))
                for i, x in slots:
                    sl = slice(i, i + x.shape[1])
                    np.testing.assert_array_equal(x @ original[sl] > 0, x @ q[sl] > 0)

    def test_rejects_damaged_or_mismatched_payloads(self):
        full = (ROOT / "agent-22-4bit.bin").read_bytes()
        compact = (ROOT / "compact-17.bin").read_bytes()
        for reader, valid, other in ((decode, full, compact), (decode_compact, compact, full)):
            for bad in (
                b"",
                valid[:-1],
                valid + b"\0",
                other,
                bytes([valid[0] | 7]) + valid[1:],
                bytes([valid[0] & 15]) + valid[1:],
            ):
                with self.subTest(payload=bad), self.assertRaises(ValueError):
                    reader(bad)
        with self.assertRaisesRegex(ValueError, "padding"):
            decode_compact(compact[:-1] + bytes([compact[-1] | 128]))

    def test_signed_limits_and_overflow(self):
        # Four-bit logits have a step of two. The remaining gates are integers.
        logits = [-16, -2, 0, 14]
        gates = [-8, 7] * 9
        bits, policy, shared = decode(encode(0, 4, (logits, gates)))
        self.assertEqual((bits, policy + shared), (0, logits + gates))
        with self.assertRaisesRegex(ValueError, "out of range"):
            encode(0, 4, (logits, [8] + gates[1:]))
        with self.assertRaisesRegex(ValueError, "number"):
            encode(0, 4, (logits, gates[:-1]))

    def test_sensor_matching(self):
        self.assertEqual(lookup([7, 12, -1, -1], 3, 0), 3)
        self.assertEqual(lookup([7, 12, -1, -1], 3, 1), 7)
        self.assertEqual(lookup([7, 12, -1, -1], 65535, 2), 65535)
        self.assertEqual(lookup([7, 12, 1, 0], 65535, 2), 7)
        data = tasks(24, 4, 4, True, 7330)
        rooms = [room(data, i, 0, 25110000) for i in range(24)]
        bank = pack(rooms)
        params = read(2, 4)["weights"]
        for rule in (1, 2):
            book = np.array([np.array(env.images[1]) ^ [1, 3, 7, 15] for env in rooms], np.int32)
            actions = np.arange(24) % 4
            outcomes = visit(params, 2, bank, book, actions, rule)
            for i, env in enumerate(rooms):
                view = tuple(lookup(book[i], v, rule) for v in env.images[1])
                old = env.images
                env.images = (env.images[0], view, *env.images[2:])
                result = replay(
                    params, 2, env, 1, one=True, catalogue=book[i].tolist(), wanted=actions[i]
                )[0]
                env.images = old
                self.assertEqual(result, outcomes[i].tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
