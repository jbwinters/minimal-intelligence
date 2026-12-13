"""Retrain a smaller symmetric policy, without adding sensors or supervision."""

import json
from argparse import ArgumentParser
from time import monotonic

import numpy as np

from motion.game import size
from motion.train import bank, evolve
from motion.walk import ROOT, dim

SAVE = ROOT / "smaller"
SEEDS = tuple(range(20))


class Restricted:
    @staticmethod
    def count(b):
        return 8 + b + b * (b + 1)

    @staticmethod
    def expand(b, weights):
        table = np.atleast_2d(weights)
        if table.shape[1] != Restricted.count(b):
            raise ValueError("wrong coefficient count")
        out = np.zeros((len(table), size(b)))
        out[:, 0] = table[:, 0]
        out[:, 2] = table[:, 1]
        start = dim(b)
        out[:, 4 + 4 * b : start] = table[:, 2:-6]
        out[:, start : start + 4] = table[:, -6:-2]
        out[:, start + 4 + b] = table[:, -2]
        out[:, start + 7 + b] = table[:, -1]
        out[:, start + 8 + b] = 1.0  # Always copy when retention fires.
        return out


def path(b, s):
    return SAVE / f"policy-{b}-{s}.json"


def read(b, s):
    return json.loads(path(b, s).read_text())["best"]


def train(b):
    start = monotonic()
    dev = bank(15000000, 216)
    SAVE.mkdir(exist_ok=True)
    for s in SEEDS:
        dest = path(b, s)
        if dest.exists():
            continue
        training = bank(14000000 + 10000 * s, 1800)
        value = evolve(b, s, training, dev, architecture=Restricted)
        temp = dest.with_suffix(".pending")
        temp.write_text(json.dumps(value, indent=2) + "\n")
        temp.replace(dest)
        print(b, s, value["best"]["fitness"], round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--bits", type=int, choices=(0, 1, 2), required=True)
    train(p.parse_args().bits)
