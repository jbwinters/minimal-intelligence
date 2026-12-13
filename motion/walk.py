"""Evolution of a small local movement policy on scalar goal rewards."""

import argparse
import json
import time
from pathlib import Path
from random import Random

import numpy as np

from motion.native import kernel

ROOT = Path(__file__).resolve().parent
STATS = (
    "reward",
    "goal_1",
    "goal_2",
    "goal_4",
    "goal_8",
    "goal_16",
    "goal",
    "all",
    "capped_mean",
    "steps",
    "capped_95",
)
KINDS = (
    "sample",
    "greedy",
    "uniform",
    "no_return",
    "wall",
    "counts",
    "rotor",
    "hide_neighbors",
    "hide_current",
    "no_writes",
)


def dim(bits):
    return 4 + 5 * bits + bits * (bits + 1)


def simulate(par, bits, graphs, budget=4, kind="sample", trace=False):
    params = np.ascontiguousarray(np.atleast_2d(par), dtype=np.float64)
    graphs = np.ascontiguousarray(np.atleast_2d(graphs), dtype=np.int32)
    if params.shape[1] != dim(bits) or not 0 <= bits <= 5:
        raise ValueError("parameter shape mismatch")
    if not np.all(np.isfinite(params)) or np.max(abs(params)) > 32:
        raise ValueError("invalid weight range")
    if not 1 <= budget <= 128:
        raise ValueError("invalid step budget")
    result = np.empty((len(params), len(graphs), len(STATS)), dtype=np.float64)
    path = np.full(1 + int(graphs[0, 0]) * budget, -1, dtype=np.int32) if trace else None
    walk = kernel("walk", "walk")
    status = walk(
        bits,
        KINDS.index(kind),
        len(params),
        params,
        len(graphs),
        graphs.shape[1],
        graphs,
        budget,
        result,
        path.ctypes.data if trace else None,
    )
    if status:
        raise ValueError(f"invalid simulation input, kernel status {status}")
    if trace:
        return result, path[: int(result[0, 0, 9]) + 1].tolist()
    return result


def pack(room, seed):
    tiles = sorted(room.ground)
    index = {p: i for i, p in enumerate(tiles)}
    rng = Random(seed)
    row = [len(tiles), index[room.start], rng.randrange(4), rng.getrandbits(31)]
    for p in tiles:
        row.extend(index.get(p + d, -1) for d in room.directions)
    return row


def batch(rows):
    arr = np.full((len(rows), max(map(len, rows))), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        arr[i, : len(row)] = row
    return arr


def generate(base, count, sizes=(7, 11, 15)):
    from world import maze

    return batch(
        [
            pack(maze(sizes[i % len(sizes)], 2, Random(base + i)), base + i + 70000000)
            for i in range(count)
        ]
    )


def train(bits, seed, bank, validation, generations=450, pop=48, sample=64, budget=4):
    """Truncation selection with elitism, sparse mutations and full restarts.

    Fitness is shared across a batch of mazes and does not include policies,
    demonstrations, preferred turns or directions to unseen goals.
    """
    start = time.monotonic()
    rng = np.random.default_rng(1800 + seed)
    pool = rng.normal(size=(pop, dim(bits))) * 2.5
    best = None
    curve = []
    for gen in range(1, generations + 1):
        mazes = bank[rng.integers(len(bank), size=sample)]
        mazes[:, 3] = rng.integers(2**31, size=sample)
        utility = simulate(pool, bits, mazes, budget)[:, :, 0].mean(axis=1)
        elite = pool[np.argsort(-utility, kind="stable")[: max(4, pop // 6)]]
        if gen == 1 or gen % 25 == 0 or gen == generations:
            report = simulate(elite, bits, validation, budget).mean(axis=1)
            i = int(report[:, 0].argmax())
            candidate = dict(
                generation=gen, validation=report[i].tolist(), weights=elite[i].tolist()
            )
            if best is None or report[i, 0] > best["validation"][0]:
                best = candidate
            curve.append([gen, float(utility.max()), *report[i, [0, 6, 7, 8]].tolist()])
            if gen == 1 or gen % 100 == 0 or gen == generations:
                print(
                    f"b={bits} seed={seed} gen={gen}/{generations} "
                    f"elapsed={time.monotonic() - start:.1f}s score={best['validation'][0]:.5f} "
                    f"goal={best['validation'][6]:.4f}",
                    flush=True,
                )
        # Mix small dense mutations with sparse, topology-changing mutations.
        parent = elite[rng.integers(len(elite), size=pop)]
        scale = np.exp(rng.uniform(-2.3, 1.4, size=(pop, 1)))
        mask = rng.random(pool.shape) < rng.choice([0.15, 0.5, 1.0], size=(pop, 1))
        pool = np.clip(parent + scale * mask * rng.normal(size=pool.shape), -12.0, 12.0)
        pool[: len(elite)] = elite
        pool[len(elite)] = best["weights"]
        pool[-2:] = rng.uniform(-4, 4, size=(2, dim(bits)))
    return dict(
        bits=bits,
        seed=seed,
        generations=generations,
        population=pop,
        batch=sample,
        budget=budget,
        params=dim(bits),
        best=best,
        curve=curve,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--generations", type=int, default=450)
    parser.add_argument("--pop", type=int, default=48)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--dest", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        training = generate(10000000 + seed * 10000, 3000)
        validation = generate(11000000, 384)
        for b in args.bits:
            result = train(
                b, seed, training, validation, args.generations, args.pop, args.batch, args.budget
            )
            (args.dest / f"walk-{b}-{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
