"""Private picture noise and the cost of an exact recognition assumption."""

import json
from dataclasses import replace

import numpy as np
import torch

from binary.contact import ROOT, Team, acquire, pack, room, tasks

BASE, SEED, N, T = 22500000, 514070, 240, 64
NOISE = (0.0, 0.01, 0.05, 0.10)
KIND = ("identity", "within_two", "nearest_full")


def lookup(values, picture, rule):
    if not rule:
        return picture
    best = 17 if rule == 2 and values[-1] >= 0 else 3
    found = picture
    for candidate in values:
        if candidate < 0:
            break
        d = (int(picture) ^ int(candidate)).bit_count()
        if d < best:
            found, best = candidate, d
    return found


class CameraTeam(Team):
    def __init__(self, n, rule):
        super().__init__(n, 4, 2, KIND[rule])
        self.recognition = rule

    def catalogue_update(self, book, speaker):
        adjusted = speaker.copy()
        if self.recognition:
            for row, entries in zip(adjusted, book):
                if row[0] and row[6] >= 0:
                    row[6] = lookup(entries, row[6], self.recognition)
        return acquire(book, adjusted)


def experiment():
    data = tasks(N, T, 4, True, SEED)
    rng = np.random.default_rng(SEED + 194)
    players = {(q, k): CameraTeam(N, k) for q in NOISE for k in range(3)}
    for j in range(T):
        rooms = [room(data, i, j, BASE) for i in range(N)]
        draw = rng.random((N, 2, 4, 16))
        for q in NOISE:
            masks = (draw < q) @ (1 << np.arange(16))
            noisy = []
            for env, changes in zip(rooms, masks):
                views = tuple(
                    tuple((m ^ np.array(pic)).tolist()) for m, pic in zip(changes, env.images)
                )
                noisy.append(replace(env, images=views + env.images[2:]))
            batch = pack(noisy)
            for k in range(3):
                players[q, k].step(batch, data.randomizer[:, j], torch.zeros(N, dtype=torch.bool))
        if (j + 1) % 16 == 0:
            print(j + 1, flush=True)
    rows = []
    for (q, k), player in players.items():
        result = player.finish()
        result["noise"] = q
        rows.append(result)
        print(q, KIND[k], round(result["rate"], 4), round(result["last8"], 4), flush=True)
    return dict(base=BASE, seed=SEED, n=N, t=T, rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = experiment()
    (ROOT / "sensors.json").write_text(json.dumps(out, indent=2) + "\n")
