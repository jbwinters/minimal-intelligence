"""Test layouts and fast, paired movement evaluation."""

import argparse
import json
from random import Random

import numpy as np

from motion.walk import ROOT, STATS, batch, pack, simulate

FAMILIES = (
    ("original", 7),
    ("original", 11),
    ("original", 15),
    ("original", 23),
    ("original", 31),
    ("original", 51),
    ("tree", 31),
    ("kruskal", 31),
    ("open", 31),
    ("rooms", 31),
    ("comb", 31),
    ("islands", 31),
)
BASELINES = ["uniform", "no_return", "wall", "counts", "rotor"]
TEST_BASE = 12000000


def terrain(kind, side, seed):
    """Return a connected maze. Only geometry and start matter to movement."""
    from world import Maze, maze

    rng = Random(seed)
    if kind == "original":
        return maze(side, 2, rng)
    if side % 2 == 0 or side < 7:
        raise ValueError("expected an odd side >= 7")
    middle = side // 2
    if kind in ("open", "rooms", "comb", "islands"):
        ground = {x + side * y for x in range(1, side - 1) for y in range(1, side - 1)}
        if kind == "rooms":
            # Four rooms. One crossing in each half of each divider.
            ground = {p for p in ground if middle not in divmod(p, side)}
            for low, high in [(1, middle), (middle + 1, side - 1)]:
                ground.add(middle + side * rng.randrange(low, high))
                ground.add(rng.randrange(low, high) + side * middle)
        if kind == "comb":
            spine = rng.choice((1, side - 2))
            ground = {p for p in ground if p // side == spine or p % side % 2}
        if kind == "islands":
            # Independent square pillars on a regular lattice.
            for y in range(2, side - 3, 4):
                for x in range(2, side - 3, 4):
                    if rng.random() < 0.8:
                        ground.difference_update([x + side * y + z for z in (0, 1, side, side + 1)])
    elif kind in ("tree", "kruskal"):
        nodes = {x + side * y for x in range(1, side - 1, 2) for y in range(1, side - 1, 2)}
        ground = set(nodes)
        edges = [(p, q) for p in sorted(nodes) for q in (p + 2, p + 2 * side) if q in nodes]
        parent = {p: p for p in nodes}

        def root(p):
            while p != parent[p]:
                parent[p] = parent[parent[p]]
                p = parent[p]
            return p

        rng.shuffle(edges)
        for p, q in edges:
            a, b = root(p), root(q)
            if a != b or (kind == "kruskal" and rng.random() < 0.15):
                parent[a] = b
                ground.add((p + q) // 2)
    else:
        raise ValueError(kind)
    start, door, *buttons = rng.sample(sorted(ground), 10)
    return Maze(side, frozenset(ground), start, door, tuple(buttons))


def load(bits, seed):
    path = ROOT / "weights" / f"walk-{bits}-{seed}.json"
    return json.loads(path.read_text())["best"]


def representative(bits):
    by_reward = sorted(range(10), key=lambda s: (load(bits, s)["validation"][0], s))
    return by_reward[4]


def conditions():
    for kind in BASELINES:
        yield kind, 0, [-1], np.zeros((1, 4))
    for bits in range(5):
        yield (
            "sample",
            bits,
            list(range(10)),
            np.array([load(bits, seed)["weights"] for seed in range(10)]),
        )
        seed = representative(bits)
        for kind in (
            ["greedy", "hide_neighbors", "hide_current", "no_writes"] if bits else ["greedy"]
        ):
            yield kind, bits, [seed], np.array([load(bits, seed)["weights"]])


def evaluate(family, side, offset, count, budget=4):
    graphs = batch(
        [pack(terrain(family, side, i), i + 704031) for i in range(offset, offset + count)]
    )
    data = []
    for kind, bits, seeds, params in conditions():
        scores = simulate(params, bits, graphs, budget, kind)
        for seed, per_maze in zip(seeds, scores):
            values = dict(zip(STATS, per_maze.mean(axis=0).tolist()))
            values = {k: v for k, v in values.items() if v >= 0}
            values.update(
                kind=kind,
                bits=bits,
                seed=seed,
                bottom_5pct_goal=float(np.quantile(per_maze[:, 6], 0.05)),
                worst_seed=int(offset + per_maze[:, 6].argmin()),
                worst_goal=float(per_maze[:, 6].min()),
            )
            data.append(values)
    print(
        family,
        side,
        [
            (
                k,
                round(
                    float(
                        np.mean(
                            [r["goal"] for r in data if r["kind"] == "sample" and r["bits"] == k]
                        )
                    ),
                    4,
                ),
            )
            for k in range(5)
        ],
        flush=True,
    )
    return dict(
        family=family,
        side=side,
        offset=offset,
        count=count,
        budget=budget,
        mean_size=float(graphs[:, 0].mean()),
        agents=data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--base", type=int, default=TEST_BASE)
    p.add_argument("--output", type=str, default="movement.json")
    args = p.parse_args()
    choices = [representative(b) for b in range(5)]
    print("median validation seeds:", choices, flush=True)
    data = [evaluate(k, s, args.base + 10000 * j, args.count) for j, (k, s) in enumerate(FAMILIES)]
    (ROOT / args.output).write_text(
        json.dumps(dict(representatives=choices, groups=data), indent=2) + "\n"
    )
