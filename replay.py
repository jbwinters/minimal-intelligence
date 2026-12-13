"""Generate offline, inspectable replays from actual PyTorch rollouts."""

import argparse
import json

import torch

from benchmark import run
from brain import COLORS, ROOT, WORDS, load, parameters
from world import Mind, trial


def beliefs(mind, episode):
    """Replay only writes to memory, including the first failed listener press."""
    states = [mind.read()[1]]
    for _, color, success, _ in episode["tests"]:
        if success or not episode.get("listener"):
            mind.touch(color, success)
        states.append(mind.read()[1])
    episode["beliefs"] = states


@torch.inference_mode()
def replay(width, seed, varied, world_seed, side, count, trail=False):
    net = load(width, seed, varied=varied)
    case = trial(side, count, world_seed)
    data = run(net, case, controls=not trail, trace=True, trail=trail)
    episodes = data["runs"]
    scout = Mind(net, case.words)
    beliefs(scout, episodes[0])
    scout.enter()
    for i in (2, 3):
        beliefs(scout.copy(), episodes[i])
    for i in [1, 4] + ([] if trail else [5, 6, 7]):
        listener = Mind(net, case.words, pool=i != 7)
        word = None if i == 6 else episodes[3 if i == 4 else 0]["word"]
        episodes[i].update(listener=True, heard=word)
        listener.hear(word)
        beliefs(listener, episodes[i])
    data.update(params=parameters(net), seed=seed, varied=varied, world=world_seed, trail=trail)
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--add", type=int, nargs="*", default=[], help="Extra world seeds to include in the replay"
    )
    args = parser.parse_args()
    examples = [
        (5, 0, True, 980000, 15, 8),
        (5, 0, True, 980000, 15, 8, True),
        (148, 0, False, 980000, 15, 8),
        (148, 0, True, 980000, 15, 8),
        (5, 2, False, 980170, 15, 8),
        (5, 2, True, 980170, 15, 8),
        (5, 0, True, 980003, 11, 4),
        (5, 0, True, 980004, 7, 2),
    ] + [(5, 0, True, seed, 15, 8) for seed in args.add]
    pack = dict(words=WORDS, colors=COLORS, cases=[replay(*args) for args in examples])
    (ROOT / "traces.js").write_text(
        "const traces = " + json.dumps(pack, separators=(",", ":")) + ";\n"
    )
