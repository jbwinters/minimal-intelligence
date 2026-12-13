"""A tiny recurrent controller for a chain of two-way forks.

Run with Python and CPU PyTorch, e.g. python forks.py --widths 8 12 16 --seeds 0 1 2
A toy closed-loop test of four independent bits of memory. The simulator
supplies landmark names, heading, and a fixed dictionary. It presents the
junctions in order and lets the scout retry a blocked turn once. There is
no path planning, vision, unconstrained language or learning of weights
during evaluation. All symbols and fact combinations are in distribution.
The structured evaluation sequences differ from the random training logs.
"""

import argparse
import itertools

import torch
from torch import nn

torch.set_num_threads(1)
K = 4  # landmark names
# Input tokens: one landmark, then one event.
# Events 0..5: left open, right open, right blocked, left blocked, heard west,
# heard east. The first four describe a north-facing scout's last attempt.
# 6..8: facing north, facing south, asked which way is open.
# Four outputs: turn left, turn right, say west, say east.
N = K + 9


class Agent(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rnn = nn.GRU(N, width, batch_first=True)
        self.readout = nn.Linear(width, 4)

    def forward(self, names, events, memory=None):
        tokens = torch.stack((names, events + K), -1).flatten(1)
        seq, memory = self.rnn(EYE[tokens], memory)
        return self.readout(seq[:, 1::2]), memory


EYE = torch.eye(N)


def examples(batch, length):
    # Independent streams of local evidence and supervised questions.
    # For each landmark use its most recent evidence as the answer key.
    names = torch.randint(K, (batch, length))
    event = torch.randint(6, names.shape)
    read = torch.rand(names.shape) < 0.52
    event[read] = (torch.randint(3, names.shape) + 6)[read]
    # A new write can contradict an earlier one.
    time = torch.arange(1, length + 1)
    latest = torch.zeros(batch, length, K, dtype=torch.long)
    latest.scatter_(2, names.unsqueeze(-1), (time * ~read).unsqueeze(-1))
    i = latest.cummax(1).values.gather(2, names.unsqueeze(-1)).squeeze(-1)
    side = event.gather(1, (i - 1).clamp(min=0)) % 2
    goal = (side ^ (event == 7).long()) + 2 * (event == 8)
    return names, event, goal.masked_fill(~read | (i == 0), -100)


def train(width, seed, steps):
    torch.manual_seed(seed)
    agent = Agent(width)
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.012)
    for _ in range(steps):
        names, events, targets = examples(96, 14)
        logits, _ = agent(names, events)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return agent.eval()


@torch.no_grad()
def test(agent):
    # Exhaust all 16 settings, 24 scout orders, 4 changed forks and
    # 16 listener heading patterns. Only the simulator knows the answer key.
    bits = list(itertools.product(range(2), repeat=K))
    orders = list(itertools.permutations(range(K)))
    configs = list(itertools.product(bits, orders, range(K), bits))
    world, order, change, south = map(torch.tensor, zip(*configs))
    rows = torch.arange(len(world))

    def step(memory, name, event):
        if isinstance(event, int):
            event = torch.full_like(name, event)
        logits, h = agent(name[:, None], event[:, None], memory)
        return logits[:, 0].argmax(1), h

    def explore(h, name, target):
        turn, h = step(h, name, 6)
        blocked = turn != target
        # Encode only the action taken and success/failure.
        feedback = torch.where(blocked, 3 - turn, turn)
        _, h = step(h, name, feedback)
        retry, hh = step(h, name, 6)
        h = torch.where(blocked[None, :, None], hh, h)
        ok = (turn < 2) & (~blocked | (retry == target))
        return h, ok, ~blocked

    def travel(h, route, heading, target):
        turns, _ = agent(route, heading + 6, h)
        return (turns.argmax(-1) == (target.gather(1, route) ^ heading)).all(1)

    def report(h):
        names = torch.arange(K).expand(len(rows), K)
        replies, _ = agent(names, torch.full_like(names, 8), h)
        return replies.argmax(-1) - 2

    def listen(words, target):
        names = torch.arange(K).expand(len(rows), K)
        _, h = agent(names, 4 + words.clamp(0, 1))
        # Invalid words count as failures, even if the listener guessed right.
        return travel(h, order.flip(1), south, target) & (words >= 0).all(1)

    h = None
    complete = torch.ones_like(change, dtype=torch.bool)
    for name in order.T:
        h, ok, _ = explore(h, name, world[rows, name])
        complete &= ok
    recall = travel(h, order.flip(1), south, world)
    reset = travel(None, order.flip(1), south, world)
    words = report(h)
    correct = (words == world).all(1)
    guided = listen(words, world)
    # Flip one route and revisit it, without an explicit change signal.
    after = world.clone()
    after[rows, change] ^= 1
    hh, fixed, immediate = explore(h, change, after[rows, change])
    new_words = report(hh)
    revised = (new_words == after).all(1)
    # Simulate a fresh listener receiving the revised report.
    rerouted = listen(new_words, after)
    original = complete & recall & correct & guided
    # Require the scout to take the previously correct branch, observe a
    # blockage, retry successfully, and update just the changed report.
    updated = ~immediate & fixed & revised & rerouted
    results = {
        "explored": complete,
        "revisit": complete & recall,
        "reset": reset,
        "reported": complete & correct,
        "guided": complete & guided,
        "original": original,
        "both": original & updated,
    }
    return {k: int(v.sum()) for k, v in results.items()} | {"total": len(world)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[16])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()
    for seed in args.seeds:
        for width in args.widths:
            model = train(width, seed, args.steps)
            count = sum(p.numel() for p in model.parameters())
            print(f"seed={seed} width={width} params={count}", test(model), flush=True)
