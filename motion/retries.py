"""Diagnose repeated presses and the cost of an extra fixed connection."""

import json

import numpy as np
import torch

from binary.contact import pack, tasks
from binary.search import ROOT as BIN
from motion.game import game, run
from motion.routes import world
from motion.scale import strict
from motion.tiny import tiny_model
from motion.walk import ROOT, dim

BANK = 980735
FIVE = 26500000


def pair(n):
    blob = (BIN / "compact-17.bin").read_bytes()
    before, after = [tiny_model(1, blob, n) for i in range(2)]
    after.params[dim(1) + 4] = -1
    before.control, after.control = "original", "skip_marked"
    return before, after


def compare(family, n, base):
    session = tasks(n, 64, 4, True, BANK)
    agents = pair(n)
    scouts = {key: [] for key in ("original", "skip_marked", "allow16", "allow32")}

    def record(key, s, limit, cap):
        done, opened, steps, presses = s[:, :4].T
        early = (done == 0) & (steps < limit)
        if (presses[early] != cap).any() or opened[early].any():
            raise AssertionError("unexpected early termination")
        scout_stats = np.stack(
            [
                done,
                early,
                (steps >= limit) & (opened == 0),
                (steps >= limit) & (done == 0) & (opened > 0),
                steps,
                presses,
            ],
            1,
        )
        if (scout_stats[:, :4].sum(1) != 1).any():
            raise AssertionError("unaccounted scout outcome")
        scouts[key].append(scout_stats)

    for j in range(64):
        batch = pack(world(session, i, j, base, family, 8) for i in range(n))
        for a in agents:
            data = a.step(batch, session.randomizer[:, j], torch.zeros(n, dtype=torch.bool), True)
            record(a.control, data["speaker"], batch[:, 0, 4], 8)
            if a.control == "skip_marked" and data["speaker"][:, 3].max() > 4:
                raise AssertionError("pressed a switch twice")
        # The five-room kernel also exposes the identical standalone scout.
        # The switch count field controls the scout attempt budget, and is
        # invisible to the controller. Other rooms are discarded.
        for cap in (16, 32):
            batch[:, 0, 5] = cap // 2
            _, detail = run(agents[0].params, 1, batch, detail=True)
            record(f"allow{cap}", detail[0, :, 0], batch[:, 0, 4], cap)
        if j % 16 == 15:
            print(family, j + 1, flush=True)
    fields = ("escape", "attempt_cap", "timeout_locked", "timeout_open", "steps", "presses")
    stats = {k: dict(zip(fields, np.concatenate(v).mean(0).tolist())) for k, v in scouts.items()}
    pairs = [a.finish() for a in agents]
    for r in pairs:
        r["parameters"] = 17
        r["extra_fixed_connection"] = r["control"] == "skip_marked"
    print(family, stats, [(r["rate"], r["last8"]) for r in pairs], flush=True)
    return dict(n=n, base=base, family=family, scout=stats, pairs=pairs)


def previous():
    bank = pack(game(FIVE + i, (7, 11, 15)[i % 3], (2, 4, 8)[i // 3 % 3]) for i in range(576))
    agents = pair(1)
    _, result = run([a.params for a in agents], 1, bank, detail=True)
    return {
        a.control: {k: float(v.mean()) for k, v in strict(bank, d).items()}
        for a, d in zip(agents, result)
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    study = dict(
        seed=BANK,
        five_base=FIVE,
        five=previous(),
        groups=[compare("standard", 480, 26300000), compare("tree", 96, 26400000)],
    )
    (ROOT / "retries.json").write_text(json.dumps(study, indent=2) + "\n")
