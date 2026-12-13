"""Train directly from five maze outcomes. No labels or demonstration trajectories."""

import argparse
import json
import time

import numpy as np

from motion.game import game, pack, run, score, size
from motion.walk import ROOT


def bank(base, count):
    return pack(
        game(base + i, side=(7, 11, 15)[i % 3], count=(2, 4, 8)[(i // 3) % 3], train=True)
        for i in range(count)
    )


def evolve(
    bits, seed, trainset, dev, generations=1200, pop=72, n=54, copies=False, architecture=None
):
    rng = np.random.default_rng(seed + 80444)
    dim = size(bits) if architecture is None else architecture.count(bits)

    def simulate(parameters, worlds, detail=False):
        p = parameters if architecture is None else architecture.expand(bits, parameters)
        return run(p, bits, worlds, detail=detail, copies=copies)

    agents = rng.normal(size=(pop, dim)) * 2.5
    history = []
    best = None
    start = time.monotonic()
    for gen in range(1, 1 + generations):
        # Balanced sizes and switch counts, with fresh random streams.
        idx = np.arange(n) % 9 + 9 * rng.integers(len(trainset) // 9, size=n)
        cases = trainset[idx]
        cases[:, :, 3] = rng.integers(1 << 31, size=(n, 4))
        fitness = simulate(agents, cases).mean(axis=1)
        winners = agents[np.argsort(-fitness, kind="stable")[: max(4, pop // 6)]]
        if gen == 1 or gen % 25 == 0 or gen == generations:
            util, records = simulate(winners, dev, detail=True)
            val = util.mean(axis=1)
            top = int(val.argmax())
            measures = {k: float(np.mean(y)) for k, y in score(dev, records[top]).items()}
            candidate = dict(
                generation=gen,
                fitness=float(val[top]),
                measures=measures,
                weights=winners[top].tolist(),
            )
            history.append(
                [
                    gen,
                    float(fitness.max()),
                    float(val[top]),
                    measures["all_escape"],
                    measures["full"],
                ]
            )
            if best is None or best["fitness"] < val[top]:
                best = candidate
            if gen == 1 or gen % 100 == 0 or gen == generations:
                print(
                    f"b={bits} seed={seed} gen={gen} time={time.monotonic() - start:.2f} "
                    f"fitness={best['fitness']:.4f} valid={best['measures']['full']:.4f}",
                    flush=True,
                )
        parent = winners[rng.integers(len(winners), size=pop)]
        mask = rng.random(size=agents.shape) < rng.choice([0.1, 0.25, 0.6, 1.0], (pop, 1))
        scale = np.exp(rng.uniform(-2.5, 1.5, size=(pop, 1)))
        agents = np.clip(parent + scale * mask * rng.normal(size=agents.shape), -12, 12)
        agents[: len(winners)] = winners
        agents[len(winners)] = best["weights"]
        agents[-2:] = rng.uniform(-4, 4, (2, dim))
    return dict(
        bits=bits,
        seed=seed,
        params=dim,
        best=best,
        curve=history,
        generations=generations,
        pop=pop,
        sample=n,
        train=len(trainset),
        dev=len(dev),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bits", type=int, nargs="+", default=[2, 0, 1, 3, 4])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--generations", type=int, default=1200)
    p.add_argument("--pop", type=int, default=72)
    p.add_argument("--batch", type=int, default=54)
    p.add_argument("--train", type=int, default=1800)
    p.add_argument("--dev", type=int, default=216)
    p.add_argument("--dest", type=type(ROOT), default=ROOT / "weights")
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    validation = bank(15000000, args.dev)
    for seed in args.seeds:
        trainset = bank(14000000 + 10000 * seed, args.train)
        for bits in args.bits:
            out = evolve(bits, seed, trainset, validation, args.generations, args.pop, args.batch)
            (args.dest / f"actor-{bits}-{seed}.json").write_text(json.dumps(out, indent=2) + "\n")
