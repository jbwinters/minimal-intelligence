"""Reproduce the main result and guard against privileged information."""

import json
import unittest
from statistics import mean

import torch

from benchmark import run
from brain import ROOT, load, parameters
from replay import replay
from world import Mind, trial, visit


class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net = load(5, 0, varied=True)

    def test_connected_world_and_local_sensor(self):
        for side in (7, 11, 15):
            for seed in range(20):
                case = trial(side, 8, seed)
                self.assertEqual(len(set(case.words)), 8)
                self.assertNotEqual(case.first, case.changed)
                for maze in case.rooms:
                    self.assertEqual(len({maze.start, maze.door, *maze.buttons}), 10)
                    reached = set()
                    queue = [maze.start]
                    while queue:
                        p = queue.pop()
                        if p in reached:
                            continue
                        reached.add(p)
                        visible = {q for q, _ in maze.scan(p)}
                        self.assertEqual(
                            visible,
                            {
                                q
                                for q in maze.ground
                                if abs(q % side - p % side) + abs(q // side - p // side) <= 1
                            },
                        )
                        queue.extend(visible - reached)
                    self.assertEqual(reached, maze.ground)

    @torch.inference_mode()
    def test_no_rule_leak_and_frozen_parameters(self):
        saved = [p.clone() for p in self.net.parameters()]
        self.assertEqual(parameters(self.net), 561)
        for seed in range(20):
            case = trial(15, 8, seed)
            report = run(self.net, case, controls=True, trace=True)
            _, pupil, same, flip, corrected, stale, silent, unpooled = report["runs"]
            self.assertTrue(report["scores"]["full"])
            self.assertFalse(stale["escaped"])
            first_press = same["tests"][0][0]
            self.assertEqual(same["path"][: first_press + 1], flip["path"][: first_press + 1])
            self.assertNotEqual(same["tests"][0][2], flip["tests"][0][2])
            for record in report["runs"]:
                for p, q in zip(record["path"], record["path"][1:]):
                    self.assertIn(q, record["ground"])
                    self.assertIn(abs(p - q), (0, 1, 15))
            for record in (pupil, corrected, stale, silent, unpooled):
                self.assertLessEqual(len(record["tests"]), 1)
        for before, after in zip(saved, self.net.parameters()):
            self.assertTrue(torch.equal(before, after))

    @torch.inference_mode()
    def test_rename_without_changing_physics(self):
        case = trial(15, 8, 320001)
        renamed = tuple((w + 1) % 8 for w in case.words)
        a, b = (
            visit(Mind(self.net, lesson), case.rooms[0], case.first)
            for lesson in (case.words, renamed)
        )
        self.assertEqual(a.path, b.path)
        self.assertEqual(b.word, (a.word + 1) % 8)

    def test_replays_match_frozen_models(self):
        text = (ROOT / "traces.js").read_text().strip()
        saved = json.loads(text.removeprefix("const traces = ").removesuffix(";"))
        for c in saved["cases"]:
            net_width = {561: 5, 100804: 148}[c["params"]]
            fresh = replay(
                net_width,
                c["seed"],
                c["varied"],
                c["world"],
                c["runs"][0]["side"],
                len(c["lesson"]),
                c["trail"],
            )
            self.assertEqual(c, json.loads(json.dumps(fresh)))

    @torch.inference_mode()
    def test_recorded_results(self):
        # Check file consistency and rerun a complete held-out cell per model.
        for filename in ("results", "validation", "varied", "holdout"):
            data = json.loads((ROOT / (filename + ".json")).read_text())
            for row in data["rows"]:
                self.assertAlmostEqual(
                    row["means"]["full"], 1 - len(row["failures"]) / data["trials"]
                )
                if row["colors"] != 8 or row["side"] != 15:
                    continue
                net = load(row["width"], row["seed"], varied=data.get("varied", False))
                self.assertEqual(parameters(net), row["params"])
                seeds = range(data["start_seed"], data["start_seed"] + data["trials"])
                output = [run(net, trial(15, 8, i), "trail" in row["means"]) for i in seeds]
                self.assertEqual(
                    [i for i, x in zip(seeds, output) if not x["full"]], row["failures"]
                )
                for k, v in row["means"].items():
                    self.assertAlmostEqual(v, mean(float(x[k]) for x in output))


if __name__ == "__main__":
    unittest.main()
