"""A larger replication of the compact policies and their smallest packed forms."""

import json
from itertools import product
from time import monotonic

import numpy as np
import torch

from binary.compress import features, synthesize
from binary.contact import pack, room, tasks
from binary.packing import COMPACT_WIDTHS, CoefficientOverflow, decode_weights, encode_weights
from binary.pool import selected as gate
from binary.search import ROOT as BIN
from motion.routes import agent
from motion.smaller import Restricted, read
from motion.walk import ROOT

TEAM_COUNT = 3840
CHUNK = 240
BASE = 24800000
BANK = 688186


def compact_weights(b):
    s = max(range(10), key=lambda i: read(b, i)["fitness"])
    weights = read(b, s)["weights"]
    gates = []
    # Preserve all mark updates and all discrete press decisions.
    for i in range(b):
        p = 2 + b + i * (b + 1)
        x = np.array([[8, *m] for m in product((0, 8), repeat=b)], np.int32)
        gates.extend(synthesize(weights[p : p + b + 1], x))
    gates.extend(synthesize(weights[-6:-2], features(0, True)))
    # Retention has one input, the outcome {-1,0,1}, plus bias.
    patterns = np.array([[8, r] for r in (-8, 0, 8)], np.int32)
    gates.extend(synthesize(weights[-2:], patterns))
    gates.extend(gate()["weights"])
    return weights[: 2 + b], gates


def encode(b):
    trained = compact_weights(b)
    for width in COMPACT_WIDTHS:
        try:
            return encode_weights(b, width, trained, compact=True)
        except CoefficientOverflow:
            continue
    raise ValueError("no suitable packed format")


def decode(blob):
    return decode_weights(blob, compact=True)


def tiny_model(b, blob, n):
    team = agent(b, "learned", n)
    bits, weights, association = decode(blob)
    assert bits == b
    team.params = Restricted.expand(b, weights)[0]
    team.control = "compact"
    team.send.w = association
    team.listen.w = association
    return team


def bootstrap(array, seed):
    rng = np.random.default_rng(seed)
    point = float(array.mean())
    means = np.concatenate([rng.choice(array, (200, len(array))).mean(1) for _ in range(100)])
    return dict(rate=point, ci=np.quantile(means, [0.025, 0.975]).tolist())


def evaluate():
    start = monotonic()
    data = tasks(TEAM_COUNT, 64, 4, True, BANK)
    files, blobs = [], []
    for b in range(3):
        blob = encode(b)
        n = Restricted.count(b) + 6
        p = BIN / f"compact-{n}.bin"
        p.write_bytes(blob)
        _, coeff, communication = decode(blob)
        files.append(
            dict(
                name=p.name,
                width=blob[0] >> 4,
                bytes=len(blob),
                parameters=n,
                coefficients=coeff + communication,
            )
        )
        blobs.append(p.read_bytes())
    results = []
    for first in range(0, TEAM_COUNT, CHUNK):
        group = []
        for b in range(3):
            group.extend(
                [
                    agent(b, "learned", CHUNK),
                    agent(b, "avoid_reverse", CHUNK),
                    tiny_model(b, blobs[b], CHUNK),
                ]
            )
        for j in range(64):
            bank = pack(room(data, i, j, BASE) for i in range(first, first + CHUNK))
            for net in group:
                net.step(
                    bank,
                    data.randomizer[first : first + CHUNK, j],
                    torch.zeros(CHUNK, dtype=torch.bool),
                )
        results.append(np.stack([np.stack(x.results, 1)[:, :, 0] for x in group], 0))
        print(first + CHUNK, round(monotonic() - start, 1), flush=True)
    payoff = np.concatenate(results, axis=1)
    np.savez_compressed(ROOT / "boundary_trials.npz", wins=payoff.astype(np.uint8))
    rows = []
    for net, scores in zip(group, payoff, strict=True):
        b = net.bits
        tail = scores[:, -8:].mean(1)
        diff = tail - payoff[3 * b + 1, :, -8:].mean(1)
        row = dict(
            parameters=Restricted.count(b) + 6,
            bits=b,
            seed=net.seed,
            control=net.control,
            by_trial=scores.mean(0).tolist(),
            rate=bootstrap(scores.mean(1), 53189),
            post=bootstrap(scores[:, 32:].mean(1), 62515),
            last8=bootstrap(tail, 49246),
            advantage=bootstrap(diff, 92781),
        )
        rows.append(row)
        print(row["parameters"], net.control, row["last8"])
    return dict(n=TEAM_COUNT, base=BASE, seed=BANK, files=files, rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    study = evaluate()
    (ROOT / "boundary.json").write_text(json.dumps(study, indent=2) + "\n")
