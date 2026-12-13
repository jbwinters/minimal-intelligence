"""Paired evaluation of raw images, ordered events and one-word communication."""

import json
from argparse import ArgumentParser
from statistics import mean
from time import monotonic

import torch

import brain
import vision
from visual_world import Retina, run, scene


# Each sensor view is an independent noisy version of the world's clean glyph.
# Geometry, word assignments and switch effects are paired across variants.
def conditions():
    for n in (16, 36, 64):
        for noise in (0.0, 0.05, 0.10, 0.20):
            yield n, noise, "clean", 4, "best", False
            yield n, noise, "distance", 0, "best", False
        for noise in (0.0, 0.10):
            for width in (1, 2):
                yield n, noise, "clean", width, "best", False
            yield n, noise, "noisy", 4, "best", False
            yield n, noise, "clean", 4, "threshold", False
    yield 16, 0.0, "random", 4, "best", False
    yield 16, 0.0, "clean", 4, "best", True
    yield 64, 0.10, "clean", 4, "best", True


def sensor(pixels, kind, width, seed):
    if kind == "distance":
        return Retina(pixels, (0.0, -1.0, -1.0, 0.0))
    if kind == "random":
        torch.manual_seed(seed)
        return Retina.from_net(pixels, vision.Comparator(width))
    return Retina.from_net(pixels, vision.load(seed, kind, width))


def recognition(retina, case):
    # Diagnostic only. Pairing between physical switch and true word is not
    # available to the network. Count correct recognitions on unseen views.
    correct = 0
    for lesson, i in [(case.scout, 0), (case.listener, 1), (case.scout, 2), (case.listener, 3)]:
        for image, word in zip(case.rooms[i].pictures, case.case.words):
            winner = max(lesson, key=lambda item: retina.score(item[0], image))
            correct += winner[1] == word
    return correct / (4 * len(case.case.words))


@torch.inference_mode()
def evaluate(seed, base, count):
    start = monotonic()
    net = brain.load(5, seed, varied=True)
    rows = []
    for pixels, noise, kind, width, mode, trail in conditions():
        retina = sensor(pixels, kind, width, seed)
        outcomes = []
        for i in range(base, base + count):
            case = scene(i, pixels, noise)
            control = kind == "clean" and width == 4 and mode == "best" and not trail
            scores = run(net, retina, case, mode=mode, trail=trail, controls=control)
            scores["recognition"] = recognition(retina, case)
            outcomes.append(scores)
        stats = {k: mean(float(x[k]) for x in outcomes) for k in outcomes[0]}
        rows.append(
            dict(
                pixels=pixels,
                noise=noise,
                kind=kind,
                width=width,
                mode=mode,
                trail=trail,
                coeff=retina.coeff,
                means=stats,
                failures=[base + i for i, x in enumerate(outcomes) if not x["full"]],
            )
        )
        if len(rows) % 10 == 0:
            print(seed, len(rows), "conditions", round(monotonic() - start, 1), "s", flush=True)
    result = dict(seed=seed, base=base, count=count, rows=rows)
    dest = brain.ROOT / f"vision-results-{seed}.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", dest)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--base", type=int, default=523000)
    p.add_argument("--count", type=int, default=128)
    args = p.parse_args()
    for seed in args.seeds:
        evaluate(seed, args.base, args.count)
