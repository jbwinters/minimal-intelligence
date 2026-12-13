"""Probe the recurrent state without any navigation or route planner."""

import json

import torch

from brain import FAILS, OTHER, ROOT, UNKNOWN, WORKS, V, load
from world import Mind


@torch.inference_mode()
def diagnose(net):
    # Full lexicon. Force d consecutive failed presses on different switches.
    # Rotate all eight words through the target position. Each memory row sees
    # no other color ID, so the order of the physical color names is immaterial.
    rows = []
    for d in range(V):
        counts = dict(remembers_no=0, avoids_retry=0, emit=0, stable=0, update=0)
        for shift in range(V):
            lesson = tuple((i + shift) % V for i in range(V))
            m = Mind(net, lesson)
            for color in range(d):
                m.touch(color, False)
            policy, belief = m.read()
            counts["remembers_no"] += int(belief == [FAILS] * d + [UNKNOWN] * (V - d))
            # Tile 6 is a visited switch with a closed door.
            counts["avoids_retry"] += int(all(row[6] == 3 for row in policy[:d]))
            m.touch(d, True)
            counts["emit"] += int(m.say() == lesson[d])
            m.enter()
            _, belief = m.read()
            counts["stable"] += int(belief[d] == WORKS and belief.count(UNKNOWN) == V - 1)
            m.touch(d, False)
            _, belief = m.read()
            counts["update"] += int(belief[d] == FAILS and belief.count(UNKNOWN) == V - 1)
        rows.append(counts)
    # Test binding retention in isolation after d neutral events, up to 32.
    delayed = []
    for d in (0, 3, 7, 15, 31):
        good = 0
        for color in range(V):
            m = Mind(net, range(V))
            for _ in range(d):
                m.update([OTHER] * V)
            m.touch(color, True)
            good += int(m.say() == color)
        delayed.append(dict(delay=d, correct=good))
    return dict(by_failures=rows, by_delay=delayed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    records = []
    for varied in (False, True):
        for width in (148, 8, 5, 4):
            for seed in range(3):
                diag = diagnose(load(width, seed, varied=varied))
                records.append(dict(width=width, seed=seed, varied=varied, **diag))
                print(
                    width,
                    seed,
                    varied,
                    "correct after 7 misses",
                    diag["by_failures"][-1],
                    "delayed",
                    [x["correct"] for x in diag["by_delay"]],
                )
    (ROOT / "diagnostic.json").write_text(json.dumps(records, indent=2) + "\n")
