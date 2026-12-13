"""A fresh, paired test of shared context and variable transmission length."""

import argparse
import json
from collections import Counter
from math import comb
from statistics import mean

import torch

from brain import ROOT, load
from channel_benchmark import Journal, channel, explore, scene, sensor, visit


def bound(classes=8, size=32768, count=8):
    """Uniform random subset. One deterministic decode per occupied symbol."""
    assert size % classes == 0
    a = comb(size - size // classes, count) / comb(size, count)
    b = comb(size - 2 * (size // classes), count) / comb(size, count)
    return (
        classes * (1 - a) / count,
        classes * (classes - 1) * (1 - 2 * a + b) / (count * (count - 1)),
    )


def transmit(wire, palette, tag, strategy):
    if tag is None:
        return ()
    picture = palette[tag][0]
    if strategy == "rank":
        # Hand-coded control. Stable sort preserves private order on ties.
        return (sorted(palette).index((picture, tag)),)
    if strategy == "short":
        # Sender simulates the decoder on its own noisy view, never the peer's.
        for k in range(1, 4):
            prefix = wire.speak(picture, k)
            score = wire.score(picture, prefix)
            if all(score > wire.score(p, prefix) for p, t in palette if t != tag):
                return prefix
        return wire.speak(picture, 4)
    return wire.speak(picture, int(strategy))


def receive(wire, palette, packet, strategy):
    if strategy == "rank" and packet:
        return sorted(palette)[packet[0]][1]
    return wire.interpret(palette, packet)


@torch.inference_mode()
def evaluate(seed, start, count):
    net = load(5, seed, varied=True)
    wire = channel.Wire(channel.load(seed))
    retina = sensor(16, "clean", 4, seed)
    records = []
    for noise in (0.0, 0.05):
        results = {s: [] for s in ("1", "2", "3", "4", "short", "rank")}
        for i in range(start, start + count):
            case = explore(net, retina, scene(i, noise=noise))
            cache = {}
            for strategy, scores in results.items():
                packets = [transmit(wire, case.lesson_a, tag, strategy) for tag in case.sent]
                decoded = [receive(wire, case.lesson_b, p, strategy) for p in packets]
                success = []
                for stage, tag in enumerate(decoded):
                    if (stage, tag) not in cache:
                        agent = Journal(net, retina, case.lesson_b)
                        agent.hear(tag)
                        cache[stage, tag] = visit(
                            agent, case.rooms[stage], case.rules[stage], listener=True
                        ).escaped
                    success.append(cache[stage, tag])
                scores.append(
                    (
                        case.scout_ok and all(success),
                        tuple(decoded) == case.correct,
                        [len(p) for p in packets],
                    )
                )
        for strategy, scores in results.items():
            lengths = [length for _, _, row in scores for length in row]
            row = dict(
                noise=noise,
                strategy=strategy,
                lengths=dict(Counter(lengths)),
                mean_symbols=mean(lengths),
                full=sum(x[0] for x in scores),
                both_tags=sum(x[1] for x in scores),
                failures=[start + i for i, x in enumerate(scores) if not x[0]],
            )
            print(
                seed,
                noise,
                strategy,
                row["full"],
                row["both_tags"],
                row["mean_symbols"],
                flush=True,
            )
            records.append(row)
    data = dict(seed=seed, base=start, count=count, rows=records)
    (ROOT / f"context-results-{seed}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--base", type=int, default=930000)
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    print("Uniform ceiling for one and two tag identifications", bound())
    for seed in args.seeds:
        evaluate(seed, args.base, args.count)
