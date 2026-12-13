"""Evaluate the spread among motor runs on a second set of team histories."""

import json
import time

import numpy as np
import torch

from binary.contact import Team, pack, room, tasks
from binary.search import ROOT
from motion.scale import read, selected

N = 480
T = 64
BASE = 22000000
BANK = 753291


def assignments():
    for b in (0, 1, 2):
        for seed in range(10):
            yield Team(N, 4, b, seed=seed)


def interval(matrix):
    by_team = matrix.mean(1)
    rng = np.random.default_rng(93275)
    means = np.concatenate([rng.choice(by_team, (500, N)).mean(1) for _ in range(40)])
    return np.quantile(means, [0.025, 0.975]).tolist()


def replay(agents):
    data = tasks(N, T, 4, True, BANK)
    start = time.monotonic()
    for j in range(T):
        worlds = pack(room(data, i, j, BASE) for i in range(N))
        for x in agents:
            x.step(worlds, data.randomizer[:, j], torch.zeros(N, dtype=torch.bool))
        if (j + 1) % 8 == 0:
            print(j + 1, round(time.monotonic() - start, 1), flush=True)
    rows = []
    for agent in agents:
        r = agent.finish()
        r["selected"] = agent.seed == selected(agent.bits)
        r["validation"] = read(agent.bits, agent.seed)["fitness"]
        if r["selected"]:
            matrix = np.stack(agent.results, 1)[:, :, 0]
            r["interval"] = dict(
                overall=interval(matrix),
                post=interval(matrix[:, 32:]),
                final=interval(matrix[:, -8:]),
            )
            print(
                r["control"], r["parameters"], round(r["rate"], 4), round(r["last8"], 4), flush=True
            )
        rows.append(r)
    return dict(base=BASE, bank=BANK, n=N, t=T, records=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = replay(list(assignments()))
    (ROOT / "replication.json").write_text(json.dumps(result, indent=2) + "\n")
