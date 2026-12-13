"""A small signaling game. No assigned names, labels or target messages."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from brain import ROOT


class Channel(nn.Module):
    """Sender and recipient have independent parameters. The wire carries IDs."""

    def __init__(self):
        super().__init__()
        self.sender = nn.Linear(4, 8)
        self.receiver = nn.Linear(4, 8)

    def reward(self, sender_view, candidates, target):
        # Sum over all 8 possible utterances and all recipient actions, with
        # reward one only when the action is the target. No sampled gradient.
        speak = self.sender(sender_view).softmax(-1)
        # For each possible message the listener normalizes over candidates.
        listen = self.receiver(candidates).log_softmax(-1).softmax(1)
        correct = listen[torch.arange(len(target)), target]
        return (speak * correct).sum(-1)


def train(seed, steps=1800):
    torch.manual_seed(seed + 70)
    model = Channel()
    rng = torch.Generator().manual_seed(330 + seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.045)
    for _ in range(steps):
        # A local four-pixel tile only. Neither agent sees complete symbols,
        # navigation data or a multi-token utterance during training.
        tiles = torch.randint(2, (128, 8, 4), generator=rng).float() * 2 - 1
        target = torch.randint(8, (128,), generator=rng)
        selected = tiles[torch.arange(128), target]
        loss = -model.reward(selected, tiles, target).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def path(seed):
    return ROOT / "models" / f"channel-s{seed}.pt"


def load(seed):
    model = Channel()
    model.load_state_dict(torch.load(path(seed), map_location="cpu", weights_only=True))
    return model.eval()


class Wire:
    """Precompute the two learned functions on their finite input domain."""

    @torch.inference_mode()
    def __init__(self, model):
        bits = torch.arange(16)[:, None] >> torch.arange(4)
        patterns = (bits % 2).float() * 2 - 1
        self.send = model.sender(patterns).argmax(-1).tolist()
        self.listen = F.log_softmax(model.receiver(patterns), dim=-1).tolist()

    def speak(self, picture, length):
        # The supplied grammar reads consecutive groups of four pixels.
        return tuple(self.send[(picture >> (4 * i)) & 15] for i in range(length))

    def score(self, picture, message):
        return sum(self.listen[(picture >> (4 * i)) & 15][token] for i, token in enumerate(message))

    def interpret(self, lesson, message):
        if not message:
            return None
        return max(lesson, key=lambda pair: self.score(pair[0], message))[1]


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    for seed in args.seeds:
        net = train(seed)
        path(seed).parent.mkdir(exist_ok=True)
        torch.save(net.state_dict(), path(seed))
        print(seed, Wire(net).send, flush=True)
