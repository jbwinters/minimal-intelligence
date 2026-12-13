"""Regenerate representative learned weights in memory without rewriting saved files."""

import json

import torch

from decoder import model as decoder
from meaning import tied, tokenize
from motion import smaller, train
from phrases import models as phrases


def identical(title, trained, saved):
    a = trained.state_dict()
    b = saved.state_dict()
    if a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) for k in b):
        raise AssertionError(f"different tensors for {title}")
    print(title, "all weights matched", flush=True)


def main():
    torch.set_num_threads(1)
    for arm in ("unit", "learned"):
        identical(f"scalar {arm} 60", tied.train(arm, 60)[0], tied.load(arm, 60))
    identical("39-weight GRU", tokenize.train("joint", 1, 20)[0], tokenize.load("joint", 1, 20))
    identical(
        "event decoder", decoder.train("event", 32, 0, False)[0], decoder.load("event", 32, 0)
    )
    identical("two-part update", phrases.train("split", 0)[0], phrases.load("split", 0))
    actor = train.evolve(
        1, 6, train.bank(14060000, 1800), train.bank(15000000, 216), architecture=smaller.Restricted
    )
    if actor != json.loads(smaller.path(1, 6).read_text()):
        raise AssertionError("different evolution record")
    print("17-weight deployment, all 11 motor weights and validation curve matched")


if __name__ == "__main__":
    main()
