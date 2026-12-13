"""Follow-up with the same attempt cap and a repeated-picture condition."""

import json
from argparse import ArgumentParser
from time import monotonic

from motion.assess import contrast, evaluate
from motion.game import META
from motion.paired import SEEDS, matched_bank, saved
from motion.train import evolve
from motion.walk import ROOT

SAVE = ROOT / "density"
NEW = ("allowance", "copies")


def bank(arm, base, n):
    variants = matched_bank(base, n)
    if arm == "allowance":
        sparse = variants["few"]
        sparse[:, :, 5] = 8
        return sparse
    if arm != "copies":
        raise ValueError(arm)
    many = variants["many"]
    for case in many:
        a, b = case[0, META + 4 + 5 * case[0, 6:8]]
        # Assign the six alternate appearances to the two classes by
        # identity, consistently across the four independent rooms.
        first = case[0, META + 4 :: 5]
        other = sorted(int(v) for v in first if v >= 0 and v not in (a, b))
        if len(other) != 6:
            raise ValueError("expected eight distinct switches")
        all_faces = case[:, META + 4 :: 5]
        for j, v in enumerate(other):
            all_faces[all_faces == v] = a if j < 3 else b
    return many


def path(arm, s):
    return SAVE / f"{arm}-{s}.json"


def train(arm, seeds):
    SAVE.mkdir(exist_ok=True)
    validation = bank(arm, 17500000, 216)
    start = monotonic()
    for s in seeds:
        out = path(arm, s)
        if out.exists():
            continue
        training = bank(arm, 17000000 + s * 5000, 1800)
        stats = evolve(2, s, training, validation, copies=arm == "copies")
        stats["arm"] = arm
        temp = out.with_suffix(".pending")
        temp.write_text(json.dumps(stats, indent=2) + "\n")
        temp.replace(out)
        print(arm, s, "elapsed", round(monotonic() - start, 1), flush=True)


def report():
    models = []
    for arm in ("few", "many", *NEW):
        for s in SEEDS:
            record = json.loads(path(arm, s).read_text()) if arm in NEW else saved(arm, s)
            models.append((arm, s, record["best"]["weights"]))
    data = evaluate(models, 22600000, 576)
    is_negative = {
        a: [r["code"] == "negative" for r in data["rows"] if r["arm"] == a] for a in data["groups"]
    }
    data["original_contrast"] = data.pop("primary")
    data["contrasts"] = {
        a + "_minus_" + b: contrast(is_negative[a], is_negative[b])
        for a, b in [("copies", "many"), ("allowance", "few"), ("copies", "allowance")]
    }
    return data


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=NEW)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.arm:
        train(args.arm, SEEDS[args.worker :: args.workers])
    else:
        out = report()
        (ROOT / "density.json").write_text(json.dumps(out, indent=2) + "\n")
        print(out["groups"], out["contrasts"])
