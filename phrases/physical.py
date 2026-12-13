"""Test invented two-part signals in the maze after practicing only six meanings."""

import json
from time import monotonic

import numpy as np
import torch

from lexicon.embodied import batch, glyphs, task
from motion.scale import read, selected
from phrases.evaluate import Context, scenarios, setup
from phrases.models import ROOT, SEEDS

N, BASE, SEED = 240, 23200000, 970021
PROBES = (48, 192)


def schedule(n, seed):
    case = scenarios(n, "novel", seed)
    g = torch.Generator().manual_seed(seed + 1)
    hidden = case["held"]
    prompts = torch.arange(8).expand(n, 8)[~hidden].view(n, 6)
    exams = torch.arange(8).expand(n, 8)[hidden].view(n, 2)
    more = torch.rand((n, 24, 6), generator=g).argsort(-1).flatten(1)
    schedule = torch.cat([case["prompts"], exams, prompts.gather(1, more), exams], 1)
    tests = torch.zeros(schedule.size(1), dtype=torch.bool)
    tests[48:50] = True
    tests[-2:] = True
    return schedule, tests, case["mapping"]


def prepare(n=N, seed=SEED, base=BASE):
    queries, testing, orders = schedule(n, seed)
    weights = read(2, selected(2))["weights"]
    records = []
    start = monotonic()
    for j in range(queries.shape[1]):
        envs = []
        for i, q in enumerate(queries[:, j]):
            env = task(i, j, int(q), 8, base, n)
            # Supply *different* private pictures to the listener, keeping
            # the association fixed for all rooms in this team's history.
            pictures = glyphs(i, 8, base + 502303)
            env.images = (
                env.images[0],
                tuple(pictures[x] for x in orders[i].tolist()),
                env.images[2],
                env.images[3],
            )
            envs.append(env)
        records.append(batch(envs, orders.numpy(), weights, 2))
        if not (j + 1) % 48:
            print("worlds", j + 1, round(monotonic() - start, 1), flush=True)
    obs, present, trace = [torch.from_numpy(np.stack(x, 1)) for x in zip(*records)]
    g = torch.Generator().manual_seed(seed + 19333)
    # Randomly permute each public component independently in the shuffle control.
    a = torch.randint(2, queries.shape, generator=g)
    b = torch.rand((*queries.shape, 4), generator=g).argsort(-1)
    wire = (
        4 * (a[:, :, None, None] ^ torch.arange(2)[None, None, :, None]) + b[:, :, None, :]
    ).flatten(-2)
    return dict(
        query=queries,
        tests=testing,
        mapping=orders,
        observed=obs,
        present=present,
        trace=trace,
        shuffle=wire,
    )


def update(context, word, act, success, eligible):
    before = context.state
    context.observe(word, act, success)
    context.state = [
        torch.where(eligible[:, None, None], new, old) for new, old in zip(context.state, before)
    ]


def signal(words, policy):
    if policy == "fixed":
        return torch.arange(8).expand(len(words), 8)
    if policy == "constant":
        return torch.zeros_like(words)
    return words


@torch.inference_mode()
def conduct(data, net, policy, wire=None):
    n, t = data["query"].shape
    speaker = Context(net, n)
    listener = Context(net, n)
    rows = torch.arange(n)
    train, tests = [], []
    assessment = {}
    for j in range(t):
        seen = data["observed"][:, j]
        present = data["present"][:, j]
        rule = signal(speaker.propose(), policy)
        sent = rule[rows, seen]
        if wire is not None:
            received = wire[rows, sent]
        else:
            received = data["shuffle"][rows, j, sent] if policy == "shuffle" else sent
        action = listener.propose()[rows, received]
        result = data["trace"][rows, j, action]
        escaped = present & result[:, 0].bool()
        valid = present & result[:, 3].bool()
        ack = result[:, 1].bool()
        if data["tests"][j]:
            tests.append(escaped)
            if len(tests) == 2:
                # Probe controller policy for all eight meanings without
                # further physical experience or counterfactual feedback.
                exam = torch.stack(tests, 1)
                used = (rule[:, :, None] == torch.arange(8)).any(1).sum(-1)
                routed = rule if wire is None else wire.gather(1, rule)
                correct = listener.propose().gather(1, routed) == data["mapping"]
                recent = torch.stack(train[-12:], 1)
                assessment[len(train)] = dict(
                    held_out=exam.double().mean().item(),
                    both=exam.all(1).double().mean().item(),
                    last12=recent.double().mean().item(),
                    distinct=used.double().mean().item(),
                    complete=correct.all(1).double().mean().item(),
                )
                tests = []
        else:
            if policy not in ("fixed", "constant"):
                update(speaker, seen, sent, ack, valid)
            update(listener, received, action, ack, valid)
            train.append(escaped)
    training = torch.stack(train, 1).double()
    return dict(
        rate=training.mean().item(), first48=training[:, :48].mean().item(), assessments=assessment
    )


def evaluate():
    data = prepare()
    n, t = data["query"].shape
    target = data["mapping"].gather(1, data["query"])
    oracle = data["trace"][torch.arange(n)[:, None], torch.arange(t)[None], target, 0]
    if oracle.double().mean().item() < 0.9:
        raise AssertionError("verify the physical recipient picture and switch order")
    summary = dict(
        n=n,
        base=BASE,
        seed=SEED,
        actor=selected(2),
        sent=data["present"].double().mean().item(),
        accurate=(data["present"] & (data["query"] == data["observed"])).double().mean().item(),
        oracle=(data["present"] & oracle.bool()).double().mean().item(),
        rows=[],
    )
    for name in ("transfer", "flat", "split", "credit"):
        for seed in SEEDS:
            net = setup(name, seed)
            for policy in (
                ["fixed", "learn", "shuffle", "constant"] if name == "split" else ["fixed", "learn"]
            ):
                result = conduct(data, net, policy)
                summary["rows"].append(dict(name=name, seed=seed, policy=policy, **result))
                if not seed:
                    print(
                        name,
                        policy,
                        [round(q["held_out"], 3) for q in result["assessments"].values()],
                        flush=True,
                    )
    return summary


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = evaluate()
    (ROOT / "physical.json").write_text(json.dumps(report, indent=2) + "\n")
