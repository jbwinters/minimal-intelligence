"""Independent stress tests of the frozen, decoded 17-scalar model."""

import json
from dataclasses import replace

import numpy as np
import torch

from binary.change import revise
from binary.contact import pack, room, tasks
from binary.search import ROOT as BIN
from lexicon.models import SPLITS
from motion.game import META
from motion.tiny import bootstrap, tiny_model
from motion.walk import ROOT, dim

N, T, BASE, SEED = 480, 64, 25700000, 394081
STANDARD = ("normal", "shuffle", "no_feedback", "mask_pool", "no_marks", "noisy")
VARIANTS = ("fixed", "swap_two", "every16", "every8", "noise01", "noise05")


def repeated(session, period, seed):
    rng = torch.Generator().manual_seed(seed)
    maps = session.dictionary.clone()
    n, t, k = maps.shape
    pool = SPLITS["all"]
    pool = pool[(pool != torch.arange(k)).all(1)]
    for start in range(period, t, period):
        order = pool[torch.randint(len(pool), (n,), generator=rng)]
        maps[:, start : start + period] = order.gather(1, maps[:, start - 1])[:, None]
    return replace(session, dictionary=maps)


def modify(bank, changes):
    """Replace pictures at each physical switch, never a target or a legal move."""
    out = bank.copy()
    for side, delta in enumerate(changes):
        if delta is None:
            continue
        dst = out[:, side, META + 4 :: 5]
        people, locations = np.nonzero(dst >= 0)
        if len(people) != 4 * len(bank):
            raise AssertionError("each room needs four pictured switches")
        dst[people, locations] ^= delta.reshape(-1).astype(np.int32)
    return out


def scoring():
    blob = (BIN / "compact-17.bin").read_bytes()
    data = tasks(N, T, 4, True, SEED)
    fixed = tasks(N, T, 4, False, SEED)
    variants = dict(
        fixed=fixed,
        swap_two=revise(fixed, SEED + 8, partial=True),
        every16=repeated(fixed, 16, SEED + 16),
        every8=repeated(fixed, 8, SEED + 8),
    )
    players = {c: tiny_model(1, blob, N) for c in STANDARD + VARIANTS}
    for name, a in players.items():
        a.control = name
        if name == "mask_pool":
            a.send.w[-1] = a.listen.w[-1] = 0
        elif name == "no_marks":
            a.params[4 : dim(1)] = 0
    noise = torch.rand((N, T), generator=torch.Generator().manual_seed(SEED + 3910)) < 0.05
    rng = np.random.default_rng(SEED + 194)
    for j in range(T):
        cases = [room(data, i, j, BASE) for i in range(N)]
        bank = pack(cases)
        for name in STANDARD:
            players[name].step(bank, data.randomizer[:, j], noise[:, j])
        # Match rows of the packed sensory array to the indices of the
        # original switch list. Every alternative reuses the same layouts.
        views = np.array([e.images[1] for e in cases])
        index = np.array([np.argsort(e.rooms[1].buttons) for e in cases])
        own = np.take_along_axis(views, data.dictionary[:, j].numpy().argsort(1), 1)
        for name, session in variants.items():
            target = np.take_along_axis(own, session.dictionary[:, j].numpy(), 1)
            delta = np.take_along_axis(views ^ target, index, 1)
            test = modify(bank, [None, delta])
            if j in (0, 7, 8, 16, 32, 63):
                # Independently regenerate the first team on transition rounds.
                sample = pack([room(session, 0, j, BASE)])
                np.testing.assert_array_equal(test[0, :, : sample.shape[-1]], sample[0])
            players[name].step(test, data.randomizer[:, j], noise[:, j])
        draw = rng.random((2, N, 4, 16))
        for q, name in ((0.01, "noise01"), (0.05, "noise05")):
            test = modify(bank, (draw < q) @ (1 << np.arange(16)))
            players[name].step(test, data.randomizer[:, j], noise[:, j])
        if j % 8 == 7:
            print(j + 1, flush=True)
    rows = []
    scores = {name: np.stack(p.results, 1)[:, :, 0] for name, p in players.items()}
    for name, player in players.items():
        row = player.finish()
        row["parameters"] = 17
        diff = scores["normal"] - scores[name]
        row["normal_minus"] = dict(
            overall=bootstrap(diff.mean(1), 4416), last8=bootstrap(diff[:, -8:].mean(1), 5928)
        )
        rows.append(row)
        print(name, row["rate"], row["post"], row["last8"])
    return dict(n=N, t=T, base=BASE, seed=SEED, model=blob.hex(), rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = scoring()
    (ROOT / "robustness.json").write_text(json.dumps(report, indent=2) + "\n")
