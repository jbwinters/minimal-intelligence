"""Test how much of an apparent size threshold comes from token boundaries."""

import time
from argparse import ArgumentParser

import torch
from torch import nn
from torch.nn import functional as F

from meaning.evaluate import Interpreter, quantize
from meaning.lm import LOSS, PROCESSES, ROOT, STEPS, WIN, Model, logs

ARMS = ("stream", "answer", "joint")
WIDTHS = (1, 2, 3, 4)
SEEDS = tuple(range(20, 40))
SYMBOLS = torch.eye(6)
SAVE = ROOT / "grouped"


def combine(relation, observed_win):
    # Two symbols per action. Even indices mean success.
    return relation * 2 + (~observed_win).long()


class Joint(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cell = nn.GRU(6, width, batch_first=True)
        self.out = nn.Linear(width, 6)

    def forward(self, token, state=None):
        hidden, h = self.cell(SYMBOLS[token], state)
        return self.out(hidden), h


class JointInterpreter:
    def __init__(self, net, n, bits=None):
        self.net = net
        self.bits = bits
        self.h = quantize(torch.zeros((1, n, net.cell.hidden_size)), bits)

    def decide(self, visible):
        scores = self.net.out(self.h[0]).view(-1, 3, 2)
        margins = scores[:, :, 0] - scores[:, :, 1]
        action = (margins[:, 1] > margins[:, 0]).long()
        return torch.where(visible, action, 2)

    def observe(self, actual, observed_win, update=None):
        token = combine(actual, observed_win)
        _, state = self.net(token[:, None], self.h)
        state = quantize(state, self.bits)
        self.h = state if update is None else torch.where(update[None, :, None], state, self.h)


def agent(net, n, bits):
    return (JointInterpreter if isinstance(net, Joint) else Interpreter)(net, n, bits)


def loss_for(net, stream, arm):
    if arm == "joint":
        y = combine(stream[:, ::2], stream[:, 1::2] == WIN)
        pred, _ = net(y[:, :-1])
        # Include loss at the first event, predicted from the initial state.
        first = net.out.bias.expand(y.shape[0], 1, 6)
        return F.cross_entropy(torch.cat([first, pred], 1).flatten(0, 1), y.flatten())
    pred, _ = net(stream[:, :-1])
    if arm == "answer":
        return F.cross_entropy(
            pred[:, ::2, WIN : LOSS + 1].flatten(0, 1), stream[:, 1::2].flatten() - WIN
        )
    if arm == "stream":
        return F.cross_entropy(pred.flatten(0, 1), stream[:, 1:].flatten())
    raise ValueError(arm)


def count(net, arm):
    total = sum(x.numel() for x in net.parameters())
    return total - 3 * (net.cell.hidden_size + 1) if arm == "answer" else total


def model(arm, width):
    return (Joint if arm == "joint" else Model)(width)


def path_for(arm, width, seed):
    return SAVE / f"{arm}-{width}-{seed}.pt"


def load(arm, width, seed):
    net = model(arm, width)
    net.load_state_dict(
        torch.load(path_for(arm, width, seed), map_location="cpu", weights_only=True)
    )
    return net.eval()


def train(arm, width, seed, steps=STEPS):
    torch.manual_seed(8751 + seed)
    rng = torch.Generator().manual_seed(1251 + seed)
    net = model(arm, width)
    opt = torch.optim.AdamW(net.parameters(), lr=min(0.025, 0.35 / width), weight_decay=0.001)
    for i in range(steps):
        if i in (int(0.70 * steps), int(0.90 * steps)):
            opt.param_groups[0]["lr"] *= 0.25
        x = logs(rng, (96, 16), *PROCESSES["stable"])
        loss = loss_for(net, x, arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval(), float(loss.detach())


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    SAVE.mkdir(exist_ok=True)
    start = time.monotonic()
    for seed in args.seeds[args.worker :: args.workers]:
        for width in WIDTHS:
            for arm in ARMS:
                dest = path_for(arm, width, seed)
                if dest.exists():
                    continue
                trained, loss = train(arm, width, seed)
                temp = dest.with_suffix(".pending")
                torch.save(trained.state_dict(), temp)
                temp.replace(dest)
                print(
                    arm,
                    width,
                    seed,
                    count(trained, arm),
                    round(loss, 5),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
