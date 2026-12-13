"""Fit a one-dimensional, weight-tied next-token predictor to random logs."""

from argparse import ArgumentParser
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from meaning.lm import PROCESSES, ROOT, STEPS, WIN, logs
from meaning.tokenize import combine

SAVE = ROOT / "tied"
ARMS = ("unit", "learned", "bias", "last", "stream")
SEEDS = tuple(range(60, 80))


class Scalar(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.k = 5 if arm == "stream" else 6
        self.register_buffer("symbols", torch.eye(self.k), persistent=False)
        self.cell = nn.RNN(self.k, 1, bias=False, batch_first=True)
        if arm in ("unit", "last"):
            self.cell.weight_hh_l0.requires_grad_(False).fill_(float(arm == "unit"))
        if arm == "bias":
            self.bias = nn.Parameter(torch.zeros(self.k))
        else:
            self.register_buffer("bias", torch.zeros(self.k), persistent=False)

    def out(self, h):
        return h * self.cell.weight_ih_l0 + self.bias

    def forward(self, x, h=None):
        hidden, h = self.cell(self.symbols[x], h)
        return self.out(hidden), h

    def nll(self, history):
        if self.arm == "stream":
            pred, _ = self(history[:, :-1])
            return F.cross_entropy(pred.flatten(0, 1), history[:, 1:].flatten())
        events = combine(history[:, ::2], history[:, 1::2] == WIN)
        pred, _ = self(events[:, :-1])
        first = self.bias.expand(len(events), 1, -1)
        return F.cross_entropy(torch.cat((first, pred), 1).flatten(0, 1), events.flatten())

    def count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def path(arm, seed):
    return SAVE / f"{arm}-{seed}.pt"


def load(arm, seed):
    model = Scalar(arm)
    model.load_state_dict(torch.load(path(arm, seed), map_location="cpu", weights_only=True))
    return model.eval()


def train(arm, seed):
    torch.manual_seed(8751 + seed)
    rng = torch.Generator().manual_seed(1251 + seed)
    model = Scalar(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.001)
    for i in range(STEPS):
        if i in (int(0.70 * STEPS), int(0.90 * STEPS)):
            opt.param_groups[0]["lr"] *= 0.25
        data = logs(rng, (96, 16), *PROCESSES["stable"])
        loss = model.nll(data)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval(), float(loss.detach())


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    SAVE.mkdir(exist_ok=True)
    start = monotonic()
    for seed in SEEDS[args.worker :: args.workers]:
        for arm in ARMS:
            dest = path(arm, seed)
            if dest.exists():
                continue
            model, loss = train(arm, seed)
            temp = dest.with_suffix(".pending")
            torch.save(model.state_dict(), temp)
            temp.replace(dest)
            print(
                arm, seed, model.count(), round(loss, 5), round(monotonic() - start, 2), flush=True
            )
