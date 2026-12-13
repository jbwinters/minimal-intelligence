"""Run paired counterfactuals on frozen networks and fresh mazes."""

import argparse
import json
import time
from statistics import mean

import torch

from brain import ROOT, load, parameters
from world import Mind, trial, visit

LEVELS = [(7, 2), (11, 4), (15, 8)]
WIDTHS = [148, 32, 16, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1]
BASE = 710000


def listener(net, words, word, room, rule, pool=True, trail=False):
    pupil = Mind(net, words, pool)
    pupil.hear(word)
    return visit(pupil, room, rule, listener=True, trail=trail)


def run(net, case, controls=False, trace=False, trail=False):
    words, first, changed = case.words, case.first, case.changed
    start, other, region, final = case.rooms
    scout = Mind(net, words)
    initial = visit(scout, start, first, trail=trail)
    pupil = listener(net, words, initial.word, other, first, trail=trail)
    # Counterfactual pair. Identical history, position, walls, switches, lesson
    # and entry signal. Only the response to an actual press can distinguish.
    scout.enter()
    same = visit(scout.copy(), region, first, trail=trail)
    flip = visit(scout.copy(), region, changed, trail=trail)
    corrected = listener(net, words, flip.word, final, changed, trail=trail)

    reported = initial.escaped and initial.word == words[first]
    recalled = same.escaped and len(same.tests) == 1 and same.word == words[first]
    revised = (
        flip.escaped
        and flip.word == words[changed]
        and flip.tests[0][1] == first
        and not flip.tests[0][2]
    )
    full = reported and pupil.escaped and recalled and revised and corrected.escaped
    out = dict(
        scout=initial.escaped,
        word=reported,
        listener=pupil.escaped,
        recall=recalled,
        revision=revised,
        corrected=corrected.escaped,
        full=full,
        scout_steps=len(initial.path) - 1,
        scout_presses=len(initial.tests),
        same_presses=len(same.tests),
        changed_presses=len(flip.tests),
    )
    if controls:
        silent = listener(net, words, None, other, first)
        stale = listener(net, words, initial.word, final, changed)
        rotated = listener(net, words[1:] + words[:1], initial.word, other, first)
        unpooled = listener(net, words, initial.word, other, first, pool=False)
        blank = visit(Mind(net, words), region, first)
        local = visit(Mind(net, words), start, first, local=True)
        marks = run(net, case, trail=True)
        out.update(
            silent=silent.escaped,
            stale=stale.escaped,
            rotated=rotated.escaped,
            unpooled=unpooled.escaped,
            local=local.escaped,
            fresh_one=blank.escaped and len(blank.tests) == 1,
            fresh_presses=len(blank.tests),
            trail=marks["full"],
            trail_steps=marks["scout_steps"],
        )
    if trace:
        data = dict(
            lesson=words,
            first=first,
            changed=changed,
            scores=out,
            runs=[
                v.trace(r)
                for v, r in zip(
                    (initial, pupil, same, flip, corrected), (start, other, region, region, final)
                )
            ],
        )
        if controls:
            data["runs"].extend([stale.trace(final), silent.trace(other), unpooled.trace(other)])
        return data
    return out


@torch.inference_mode()
def evaluate(args):
    start = time.monotonic()
    levels = [(s, n) for s, _ in LEVELS for _, n in LEVELS] if args.crossed else LEVELS
    cases = [(s, n, [trial(s, n, args.base + i) for i in range(args.trials)]) for s, n in levels]
    rows = []
    for width in args.widths:
        for seed in args.seeds:
            net = load(width, seed, args.steps, args.varied)
            rates = []
            for side, n, trials in cases:
                outcomes = [run(net, c, width in args.controls) for c in trials]
                stats = {k: mean(float(o[k]) for o in outcomes) for k in outcomes[0]}
                rows.append(
                    dict(
                        width=width,
                        seed=seed,
                        params=parameters(net),
                        side=side,
                        colors=n,
                        means=stats,
                        failures=[i + args.base for i, o in enumerate(outcomes) if not o["full"]],
                    )
                )
                rates.append(round(stats["full"], 3))
            print(
                f"{time.monotonic() - start:.1f}s width={width} seed={seed} "
                f"params={parameters(net)} full={rates}",
                flush=True,
            )
    payload = dict(
        torch_version=str(torch.__version__),
        trials=args.trials,
        start_seed=args.base,
        steps=args.steps,
        varied=args.varied,
        rows=rows,
    )
    (ROOT / args.output).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--varied", action="store_true")
    parser.add_argument("--crossed", action="store_true")
    parser.add_argument("--base", type=int, default=BASE)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--controls", type=int, nargs="*", default=[148, 8, 4])
    parser.add_argument("--output", default="results.json")
    evaluate(parser.parse_args())
