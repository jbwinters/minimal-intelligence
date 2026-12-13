"""Charge one bit per continue/stop decision, controlled by either endpoint."""

import json
from statistics import mean

import torch

from brain import ROOT, load
from channel_benchmark import Journal, channel, explore, scene, sensor, visit


def dialog(wire, episode, tag, strategy):
    if tag is None:
        return (), 0
    picture = episode.lesson_a[tag][0]
    if strategy.isdigit():
        n = int(strategy)
        return wire.speak(picture, n), 3 * n
    # Both endpoints have a local copy of the code. The sender sees no
    # recipient scores or candidates. For 'ask' it sees only a continue bit.
    palette = episode.lesson_b if strategy == "ask" else episode.lesson_a
    for n in range(1, 4):
        msg = wire.speak(picture, n)
        candidates = [i for p, i in palette if wire.speak(p, n) == msg]
        if len(candidates) == 1 and candidates[0] == wire.interpret(palette, msg):
            return msg, 4 * n
    return wire.speak(picture, 4), 15


@torch.inference_mode()
def study(seed, base=416000, count=256):
    net = load(5, seed, varied=True)
    wire = channel.Wire(channel.load(seed))
    retina = sensor(16, "clean", 4, seed)
    results = []
    for noise in (0.0, 0.05):
        runs = {name: [] for name in ("1", "2", "3", "4", "sender", "ask")}
        for i in range(base, base + count):
            case = explore(net, retina, scene(i, noise=noise))
            cache = {}
            for strategy, data in runs.items():
                ok = case.scout_ok
                messages = []
                for stage, tag in enumerate(case.sent):
                    packet, cost = dialog(wire, case, tag, strategy)
                    choice = wire.interpret(case.lesson_b, packet)
                    key = stage, choice
                    if key not in cache:
                        m = Journal(net, retina, case.lesson_b)
                        m.hear(choice)
                        cache[key] = visit(
                            m, case.rooms[stage], case.rules[stage], listener=True
                        ).escaped
                    ok &= cache[key]
                    messages.append(cost)
                data.append((ok, messages))
        for name, data in runs.items():
            bits = [b for _, pair in data for b in pair if b > 0]
            row = dict(
                noise=noise,
                strategy=name,
                seed=seed,
                delivered=len(bits),
                total_bits=sum(bits),
                mean_bits=mean(bits),
                success=sum(ok for ok, _ in data),
                failures=[base + i for i, (ok, _) in enumerate(data) if not ok],
            )
            results.append(row)
            print(seed, noise, name, row["success"], round(mean(bits), 2), flush=True)
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = [row for seed in range(3) for row in study(seed)]
    (ROOT / "dialog.json").write_text(json.dumps(results, indent=2) + "\n")
