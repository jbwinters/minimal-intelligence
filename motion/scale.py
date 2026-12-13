"""Joint behavior as learned weights, local memory and sensory quality vary."""

import json
from time import monotonic

import numpy as np

from motion.compare import BASE, COUNT, local
from motion.game import game, pack, run, score, size
from motion.walk import ROOT


def read(b, s):
    return json.loads((ROOT / "weights" / f"actor-{b}-{s}.json").read_text())["best"]


def selected(b):
    return max(range(10), key=lambda s: read(b, s)["fitness"])


def strict(worlds, d):
    measures = score(worlds, d)
    same_packet = d[:, 2, 6] == worlds[np.arange(len(d)), 2, 13 + worlds[:, 2, 6] * 5]
    measures.update(
        literal=measures["full"] & same_packet & (d[:, 2, 3] == 1), scout_steps=d[:, 0, 2]
    )
    return measures


def reduce_values(worlds, d):
    values = strict(worlds, d)
    out = {k: float(np.mean(v)) for k, v in values.items()}
    out["median_scout_steps"] = float(np.median(values["scout_steps"]))
    out["failed"] = np.flatnonzero(~values["literal"]).tolist()
    return out


def families():
    small = [local(i) for i in range(COUNT)]
    yield "standard", small
    yield "noise", [local(i, 0.05) for i in range(COUNT)]
    for g in small:
        g.budget = 2
    yield "less_time", small
    for i, (name, family, side) in enumerate(
        [
            ("eight", "original", 15),
            ("larger", "original", 31),
            ("tree", "tree", 31),
            ("rooms", "rooms", 31),
            ("open", "open", 31),
        ]
    ):
        yield name, [game(19100000 + 10000 * i + j, side, 8, family=family) for j in range(256)]
    # One bit of difference instead of the minimum two within a parity class.
    yield (
        "close",
        [game(19150000 + j, 15, 8, fixed=[0, 1, 2, 4, 8, 16, 32, 64]) for j in range(256)],
    )


def rounded(parameters, bits):
    levels = (1 << bits) - 1
    return np.rint((parameters + 12) * (levels / 24)) * (24 / levels) - 12


def evaluate():
    start = monotonic()
    models = [[read(b, s) for s in range(10)] for b in range(5)]
    picked = [selected(b) for b in range(5)]
    print("validation selections", picked, flush=True)
    data = []
    for key, envs in families():
        layouts = pack(envs)
        rows = []
        for b in range(5):
            params = np.array([m["weights"] for m in models[b]])
            _, details = run(params, b, layouts, detail=True)
            s = picked[b]
            for seed, d in enumerate(details):
                row = dict(
                    seed=seed,
                    bits=b,
                    weights=size(b),
                    selection=seed == s,
                    val=models[b][seed]["fitness"],
                    **reduce_values(layouts, d),
                )
                row.update(kind="sample", control="normal")
                rows.append(row)
            if key not in ("standard", "eight", "larger"):
                continue
            controls = [("sample", x) for x in ("silence", "stale", "forget", "invert")]
            controls.extend((x, "normal") for x in ("greedy", "uniform", "no_return", "wall"))
            if b:
                controls.extend(
                    (x, "normal") for x in ("no_writes", "hide_neighbors", "hide_current")
                )
            controls.extend(("sample", "q" + str(i)) for i in (1, 2, 3, 4, 6, 8, 12))
            for kind, ctl in controls:
                q = ctl.startswith("q")
                p = rounded(params[s], int(ctl[1:])) if q else params[s]
                _, detail = run(
                    p, b, layouts, kind=kind, control="normal" if q else ctl, detail=True
                )
                summary = reduce_values(layouts, detail[0])
                del summary["failed"]
                rows.append(dict(kind=kind, control=ctl, bits=b, seed=s, **summary))
        chosen = [r["literal"] for r in rows if r.get("selection")]
        print(key, np.round(chosen, 3), round(monotonic() - start, 2), flush=True)
        data.append(
            dict(
                name=key,
                n=len(envs),
                mean_tiles=float(layouts[:, :, 0].mean()),
                min_tiles=int(layouts[:, :, 0].min()),
                max_tiles=int(layouts[:, :, 0].max()),
                results=rows,
            )
        )
    return dict(test_base=BASE, selected=picked, groups=data)


if __name__ == "__main__":
    report = evaluate()
    (ROOT / "scale.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
