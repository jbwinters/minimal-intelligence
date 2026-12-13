"""Regression checks for the visual memory and private signaling studies."""

import json
import unittest

import torch

import brain
import channel
import context_test as ctx
import vision
from channel_benchmark import exchange, explore, score
from vision_benchmark import sensor
from visual_world import Journal, Retina, run, scene


class VisualMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net = brain.load(5, 0, varied=True)
        cls.retina = sensor(16, "clean", 4, 0)

    def test_inputs(self):
        rng = torch.Generator().manual_seed(10)
        keys, query, _ = vision.lesson(256, 0.0, rng)
        for group in (keys, query):
            self.assertTrue((group.prod(-1) == 1).all())
        for seed in range(100):
            env = scene(seed)
            self.assertEqual(len(set(env.originals)), 8)
            self.assertTrue(all(g.bit_count() % 2 for g in env.originals))
            self.assertEqual(set(env.scout), set(env.listener))
            for room in env.rooms:
                for p, bits in zip(room.buttons, room.pictures):
                    self.assertEqual(dict(room.scan(p))[p], (brain.SWITCH, bits))

    @torch.inference_mode()
    def test_compiled_functions(self):
        rng = torch.Generator().manual_seed(923)
        for seed in range(3):
            eye = vision.load(seed, "clean")
            self.assertEqual(brain.parameters(eye), 17)
            for n in (16, 36, 64):
                r = Retina.from_net(n, eye)
                x, y = torch.randint(2, (2, 100, n), generator=rng)
                direct = eye(2 * x.float() - 1, 2 * y.float() - 1)

                def pack(bits):
                    return sum(v << i for i, v in enumerate(bits.tolist()))

                via_table = torch.tensor([r.score(pack(a), pack(b)) for a, b in zip(x, y)])
                torch.testing.assert_close(direct, via_table, atol=5e-5, rtol=1e-5)
            pair = channel.load(seed)
            self.assertEqual(brain.parameters(pair), 80)
            wire = channel.Wire(pair)
            for image in scene(604247).originals:
                bits = torch.tensor([(image >> j) & 1 for j in range(16)])
                raw = bits.view(4, 4).float() * 2 - 1
                msg = wire.speak(image, 4)
                self.assertEqual(msg, tuple(pair.sender(raw).argmax(-1).tolist()))
                vals = pair.receiver(raw).log_softmax(-1)
                self.assertAlmostEqual(
                    wire.score(image, msg), sum(float(vals[i, m]) for i, m in enumerate(msg))
                )

    @torch.inference_mode()
    def test_reordering_and_frozen_memory(self):
        for seed in range(8):
            ctx0 = scene(seed)
            m = Journal(self.net, self.retina, ctx0.scout)
            n = Journal(self.net, self.retina, tuple(reversed(ctx0.scout)))
            for agent in (m, n):
                agent.touch(ctx0.originals[0], False)
                agent.touch(ctx0.originals[2], True)
            self.assertEqual(m.events, n.events)
            self.assertNotIn("h", vars(m))
            self.assertEqual(m.say(), n.say())
            self.assertEqual(m.say(), ctx0.case.words[2])
            y = m.copy()
            y.enter()
            y.touch(ctx0.originals[2], False)
            self.assertEqual(len(m.events), 2)
            self.assertEqual(len(y.events), 4)

    @torch.inference_mode()
    def test_channel_and_collision(self):
        net = brain.load(5, 1, varied=True)
        retina = sensor(16, "clean", 4, 1)
        example = explore(net, retina, scene(604247))
        wire = channel.Wire(channel.load(1))
        messages, decoded = exchange(example, wire, wire, 4)
        self.assertEqual(messages[0], (2, 1, 4, 5))
        self.assertEqual(wire.speak(0x2AD8, 4), wire.speak(0x6E9C, 4))
        self.assertNotEqual(decoded[0], example.correct[0])
        # The listener sees only integer messages and its own unordered images.
        for k in range(5):
            proof, guesses = exchange(example, wire, wire, k)
            for packet in proof:
                self.assertEqual(len(packet), k)
                self.assertTrue(all(type(v) is int and 0 <= v < 8 for v in packet))
            self.assertEqual(guesses, tuple(wire.interpret(example.lesson_b, p) for p in proof))

    @torch.inference_mode()
    def test_metrics_and_new_worlds(self):
        for seed in range(3):
            for study in ("vision", "channel", "context"):
                data = json.loads((brain.ROOT / f"{study}-results-{seed}.json").read_text())
                for row in data["rows"]:
                    success = (
                        row["full"] if study == "context" else row["means"]["full"] * data["count"]
                    )
                    self.assertAlmostEqual(success, data["count"] - len(row["failures"]))
            eye = sensor(16, "clean", 4, seed)
            net = brain.load(5, seed, varied=True)
            wire = channel.Wire(channel.load(seed))
            for i in range(8):
                env = scene(175000 + i)
                metrics, visits = run(net, eye, env, trace=True, controls=True)
                self.assertTrue(metrics["full"])
                self.assertFalse(metrics["rotated"])
                same, flip = visits[2:4]
                event = same.tests[0][0]
                self.assertEqual(same.path[: event + 1], flip.path[: event + 1])
                case = explore(net, eye, env)
                self.assertTrue(case.scout_ok)
                for a, b in zip(case.sent, case.correct):
                    packet = ctx.transmit(wire, case.lesson_a, a, "rank")
                    self.assertEqual(ctx.receive(wire, case.lesson_b, packet, "rank"), b)
                no_update = score(net, eye, case, wire, wire, 4, {}, stale=True)
                self.assertFalse(no_update["full"])


if __name__ == "__main__":
    unittest.main()
