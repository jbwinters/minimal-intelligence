"""A recurrent language model over choice/outcome events from a signaling game."""

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
WORDS = ("match", "different", "absent", "success", "failure")
MATCH, DIFFERENT, ABSENT, WIN, LOSS = range(5)
PROCESSES = {"stable": (0.0, 0.0), "unreliable": (0.05, 0.10)}
WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
PRESENT = 0.75
STEPS = 2400
NAMES = torch.eye(len(WORDS))


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cell = nn.GRU(len(WORDS), width, batch_first=True)
        self.out = nn.Linear(width, len(WORDS))

    def forward(self, x, h=None):
        hidden, h = self.cell(NAMES[x], h)
        return self.out(hidden), h

    def count(self):
        return sum(p.numel() for p in self.parameters())


def worlds(rng, shape, flip, noise, present=PRESENT):
    """Truth is 0 when the message denotes the goal, 1 if it excludes it."""
    n, t = shape
    rnd = torch.rand(5, n, t, generator=rng)
    visible = rnd[0] < present
    changes = rnd[1] < flip
    changes[:, 0] = rnd[1, :, 0] < 0.5
    truth = changes.cumsum(1) % 2
    corrupted = rnd[2] < noise
    choices = (rnd[3] < 0.5).long()
    # Balanced latent choice for absent packets, independent of convention.
    answer = torch.where(visible, truth, (rnd[4] < 0.5).long())
    return truth, visible, corrupted, choices, answer


def logs(rng, shape, flip, noise):
    _, visible, err, choice, answer = worlds(rng, shape, flip, noise)
    observed = (choice == answer) ^ err
    rel = torch.where(visible, choice, ABSENT)
    outcome = torch.where(observed, WIN, LOSS)
    return torch.stack((rel, outcome), -1).flatten(1)


def checkpoint(process, width, seed):
    return ROOT / "weights" / f"{process}-{width}-{seed}.pt"


def load(process, width, seed):
    net = Model(width)
    net.load_state_dict(
        torch.load(checkpoint(process, width, seed), map_location="cpu", weights_only=True)
    )
    return net.eval()


def train(process, width, seed, steps=STEPS):
    torch.manual_seed(8751 + seed)
    rng = torch.Generator().manual_seed(1251 + seed)
    net = Model(width)
    optimizer = torch.optim.AdamW(net.parameters(), lr=min(0.025, 0.35 / width), weight_decay=0.001)
    for i in range(steps):
        x = logs(rng, (96, 16), *PROCESSES[process])
        if i in (int(0.70 * steps), int(0.90 * steps)):
            optimizer.param_groups[0]["lr"] *= 0.25
        # Teacher forcing on the entire interleaved stream. The first choice
        # has no preceding token. All following tokens contribute to loss.
        pred, _ = net(x[:, :-1])
        loss = F.cross_entropy(pred.flatten(0, 1), x[:, 1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
    return net.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", nargs="+", choices=PROCESSES, default=list(PROCESSES))
    parser.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=range(5))
    args = parser.parse_args()
    (ROOT / "weights").mkdir(exist_ok=True)
    t = time.monotonic()
    for seed in args.seeds:
        for width in args.widths:
            for process in args.processes:
                path = checkpoint(process, width, seed)
                if path.exists():
                    continue
                model = train(process, width, seed)
                tmp = path.with_suffix(".pending")
                torch.save(model.state_dict(), tmp)
                tmp.replace(path)
                print(
                    process,
                    "width",
                    width,
                    "seed",
                    seed,
                    "params",
                    model.count(),
                    "elapsed",
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
