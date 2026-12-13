"""Reproduce literal five-escape scores with an independent C11 implementation."""

import json

import numpy as np

from motion.game import game, pack, run
from motion.retries import pair
from motion.walk import ROOT
from pocket.check import load


def evaluate(lib, layout, protect):
    out = np.empty((5, 7), np.int32)
    marks = np.empty(layout[:, 0].max(), np.uint8)

    def play(j, index, prior=-1, one=0, changed=False):
        maze = layout[index].copy()
        if changed:
            maze[6] = maze[7]
        lib.recall(maze, int(prior), one, protect, marks, out[j])
        return int(out[j, 6]) if out[j, 0] else -1

    packet = play(0, 0)
    play(1, 1, packet, one=1)
    play(2, 2, out[0, 6], one=1)
    updated = play(3, 2, out[0, 6], changed=True)
    play(4, 3, updated, one=1, changed=True)
    return out


def main():
    lib = load()
    count = 0
    baseline = pair(1)[0].params
    for test in json.loads((ROOT / "visits.json").read_text()):
        n, base, large = test["n"], test["base"], test["large"]
        layouts = pack(
            game(
                base + i, 31 if large else (7, 11, 15)[i % 3], 8 if large else (2, 4, 8)[i // 3 % 3]
            )
            for i in range(n)
        )
        _, original = run(baseline, 1, layouts, detail=True)
        fresh = np.stack([evaluate(lib, g, False) for g in layouts])
        np.testing.assert_array_equal(fresh, original[0])
        revised = np.stack([evaluate(lib, g, True) for g in layouts])
        for env, trial in zip(layouts, revised):
            first, changed = env[0, 6], env[2, 7]
            assert trial[:, 0].all()
            assert trial[1, 3] == trial[2, 3] == trial[4, 3] == 1
            assert trial[0, 6] == trial[2, 6] == env[0, 13 + 5 * first]
            assert trial[3, 4] == env[2, 6] and trial[3, 6] == env[2, 13 + 5 * changed]
        stats = test["rows"]["failed"]
        assert stats["literal"] == 1.0
        assert stats["steps"] == revised[:, :, 2].sum(1).mean()
        assert stats["presses"] == revised[:, 0, 3].mean()
        assert stats["retry"] == revised[:, 3, 3].mean()
        count += n
    print(
        f"C11 matched the original actor and solved {count:,} five-escape trials with failure flags"
    )


if __name__ == "__main__":
    main()
