"""Matched training conditions for the two-versus-eight study in PLAN.md."""

import argparse
import json
import time

from motion.game import META, game, pack
from motion.train import evolve
from motion.walk import ROOT

ARMS = ("few", "mixed", "many")
SEEDS = tuple(range(20, 56))
SAVE = ROOT / "paired"


def matched_bank(base, count, train=True):
    examples = [game(base + i, side=(7, 11, 15)[i % 3], count=8, train=train) for i in range(count)]
    dense = pack(examples)
    variants = {"many": dense, "mixed": dense.copy(), "few": dense.copy()}
    for i, env in enumerate(examples):
        # Keep both potential solutions at identical positions in every arm.
        others = sorted(set(range(8)) - {env.first, env.second})
        for arm, k in [("few", 2), ("mixed", (2, 4, 8)[(i // 3) % 3])]:
            v = variants[arm][i]
            v[:, 5] = k
            for rec, room in zip(v, env.rooms):
                pos = {p: j for j, p in enumerate(sorted(room.ground))}
                for c in others[k - 2 :]:
                    rec[META + 5 * pos[room.buttons[c]] + 4] = -1
    return variants


def model_file(arm, seed):
    return SAVE / f"{arm}-{seed}.json"


def saved(arm, seed):
    return json.loads(model_file(arm, seed).read_text())


def fit(seeds, arms):
    SAVE.mkdir(exist_ok=True)
    val = matched_bank(17500000, 216)
    start = time.monotonic()
    for seed in seeds:
        missing = [arm for arm in arms if not model_file(arm, seed).is_file()]
        if not missing:
            continue
        sets = matched_bank(17000000 + seed * 5000, 1800)
        for arm in missing:
            print(f"starting {arm} {seed} at {time.monotonic() - start:.1f}s", flush=True)
            result = evolve(2, seed, sets[arm], val[arm])
            result.update(arm=arm)
            path = model_file(arm, seed)
            temp = path.with_suffix(".pending")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(path)
        del sets
    print("done", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = p.parse_args()
    if not 0 <= args.worker < args.workers:
        p.error("worker out of range")
    fit(SEEDS[args.worker :: args.workers], args.arms)
