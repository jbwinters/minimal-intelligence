"""Re-score the previous 561- and 658-weight systems on identical rooms."""

import argparse
import json
import time

import torch

import benchmark
import brain
import channel
import channel_benchmark as protocol
from motion.game import game
from motion.walk import ROOT
from vision_benchmark import sensor
from visual_world import scene

BASE = 19000000
COUNT = 576


def condition(i):
    # Every size by every count, with a different random seed per trial.
    return BASE + i, (7, 11, 15)[i % 3], (2, 4, 8)[i // 3 % 3]


def environment(i, noise=0.0):
    seed, side, count = condition(i)
    return scene(seed, pixels=16, noise=noise, side=side, count=count)


def local(i, noise=0.0):
    seed, side, count = condition(i)
    case = game(seed, side, count)
    visual = environment(i, noise)
    if case.rooms != visual.case.rooms or (case.first, case.second) != (
        visual.case.first,
        visual.case.changed,
    ):
        raise AssertionError("world mismatch")
    case.images = tuple(camera.pictures for camera in visual.rooms)
    return case


@torch.inference_mode()
def evaluate(seed, n):
    agent = brain.load(5, seed, varied=True)
    retina = sensor(16, "clean", 4, seed)
    code = channel.Wire(channel.load(seed))
    measures = dict(planner=[], trail=[], visual=[], noise=[])
    for i in range(n):
        env = environment(i)
        for name in ("planner", "trail"):
            result = benchmark.run(agent, env.case, trail=name == "trail")
            measures[name].append(
                [int(result["full"]), int(result["listener"]), result["scout_steps"]]
            )
        for name, case in [("visual", env), ("noise", environment(i, 0.05))]:
            events = protocol.explore(agent, retina, case)
            result = protocol.score(agent, retina, events, code, code, 4, {})
            measures[name].append([int(result["full"]), int(result["first"]), None])
    answer = []
    for kind, records in measures.items():
        full, listener, steps = zip(*records)
        answer.append(
            dict(
                kind=kind,
                seed=seed,
                full=sum(full) / n,
                listener=sum(listener) / n,
                steps=sum(steps) / n if steps[0] is not None else None,
                failed=[BASE + i for i, v in enumerate(full) if not v],
            )
        )
    return answer


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--output", default="previous.json")
    args = p.parse_args()
    start = time.monotonic()
    rows = []
    for seed in range(3):
        scores = evaluate(seed, args.count)
        rows.extend(scores)
        print(seed, [(s["kind"], s["full"]) for s in scores], time.monotonic() - start, flush=True)
    (ROOT / args.output).write_text(
        json.dumps(dict(base=BASE, count=args.count, rows=rows), indent=2) + "\n"
    )
