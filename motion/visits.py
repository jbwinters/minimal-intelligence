"""Check separate memory for trying versus seeing a switch."""

import json

import numpy as np

from motion.game import game, pack, run
from motion.reference import episode
from motion.retries import pair
from motion.scale import strict
from motion.walk import ROOT


def evaluate(base, n, large):
    cases = [
        game(base + i, 31 if large else (7, 11, 15)[i % 3], 8 if large else (2, 4, 8)[i // 3 % 3])
        for i in range(n)
    ]
    bank = pack(cases)
    normal, skip = [a.params for a in pair(1)]
    _, reference = run([normal, skip], 1, bank, detail=True)
    rows = {}
    for name, p, mode in [
        ("original", normal, "normal"),
        ("visited", skip, "normal"),
        ("defer", skip, "defer"),
        ("failed", skip, "failed"),
    ]:
        results = np.array([[u[0] for u in episode(p, 1, c, intervention=mode)] for c in cases])
        if mode == "normal":
            np.testing.assert_array_equal(results, reference[int(name == "visited")])
        row = {k: float(v.mean()) for k, v in strict(bank, results).items()}
        rows[name] = row
        print(base, name, row["literal"], row["steps"], flush=True)
    return dict(base=base, n=n, large=large, rows=rows)


if __name__ == "__main__":
    output = [evaluate(26600000, 1152, False), evaluate(26700000, 128, True)]
    (ROOT / "visits.json").write_text(json.dumps(output, indent=2) + "\n")
