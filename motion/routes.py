"""Matched movement controls inside the two-agent no-lesson task."""

import json
from time import monotonic

import torch

from binary.contact import room, tasks
from motion.game import pack
from motion.smaller import read
from motion.terrain import terrain
from motion.walk import ROOT, dim
from world import Maze

CONTROLS = ("learned", "uniform", "avoid_reverse", "turns_only")


def agent(b, mode, n):
    from binary.contact import Team
    from motion.smaller import Restricted

    choice = max(range(10), key=lambda s: read(b, s)["fitness"])
    obj = Team(n, 4, b, seed=0)
    obj.seed = choice
    obj.control = mode
    obj.params = Restricted.expand(b, read(b, choice)["weights"])[0]
    if mode == "turns_only":
        obj.params[4 : dim(b)] = 0.0
    elif mode in ("avoid_reverse", "uniform"):
        obj.params[: dim(b)] = 0.0
        if mode == "avoid_reverse":
            obj.params[2] = -32.0
    return obj


def world(data, i, j, base, family, budget):
    side = 31 if family == "large" else None
    env = room(data, i, j, base, side)
    if family not in ("standard", "large"):
        # Keep the private appearances, hidden pairing and movement streams.
        # Only the first two rooms participate in this benchmark.
        layouts = []
        for a in (0, 1):
            g = terrain(family, 31, base * 3 + 2 * (len(data.query) * j + i) + a)
            layouts.append(Maze(g.side, g.ground, g.start, g.door, g.buttons[:4]))
        env.rooms = (*layouts, *layouts)
    env.budget = budget
    return env


def experiment():
    start = monotonic()
    groups = []
    for family, budget in [
        ("standard", 8),
        ("standard", 2),
        ("tree", 8),
        ("rooms", 8),
        ("open", 8),
        ("large", 8),
    ]:
        n = 240 if family == "standard" else 96
        base = 24200000 if family == "standard" else 24400000
        data = tasks(n, 64, 4, True, 663892)
        models = [agent(b, mode, n) for b in range(3) for mode in CONTROLS]
        for j in range(64):
            bank = pack(world(data, i, j, base, family, budget) for i in range(n))
            for model in models:
                model.step(bank, data.randomizer[:, j], torch.zeros(n, dtype=torch.bool))
        rows = [obj.finish() for obj in models]
        for row in rows:
            # Report the size of the source network being intervened on.
            b = row["bits"]
            row["parameters"] = 14 + b * (b + 2)
        print(
            family,
            budget,
            [round(r["last8"], 3) for r in rows],
            round(monotonic() - start, 1),
            flush=True,
        )
        groups.append(dict(family=family, budget=budget, n=n, base=base, rows=rows))
    return groups


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = experiment()
    (ROOT / "routes.json").write_text(json.dumps(report, indent=2) + "\n")
