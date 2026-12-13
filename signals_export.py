"""Export tiny trained lookup tables for the offline communication lab."""

import json

import torch

from brain import ROOT
from channel import Wire, load
from visual_world import scene

WORLDS = [930001, 604247, 930006, 930013, 930033]


def example(seed, noise):
    env = scene(seed, noise=noise)
    words = env.case.words

    def palette(lesson):
        return [dict(bits=image, identity=words.index(word)) for image, word in lesson]

    return dict(
        seed=seed,
        noise=noise,
        a=palette(env.scout),
        b=palette(env.listener),
        first=env.case.first,
        changed=env.case.changed,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    agents = [vars(Wire(load(i))) for i in range(3)]
    worlds = [example(s, n) for s in WORLDS for n in (0.0, 0.05)]
    packed = json.dumps(dict(agents=agents, worlds=worlds), separators=(",", ":"))
    (ROOT / "signals-data.js").write_text("const lab = " + packed + ";\n")
