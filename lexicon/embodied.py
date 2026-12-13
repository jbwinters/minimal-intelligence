"""Private pictures, an unknown shared code, two real maze rollouts per round."""

import argparse
import json
from dataclasses import replace
from random import Random
from time import monotonic

import numpy as np
import torch

from lexicon.cooperate import conditions, play, sessions
from lexicon.models import ROOT
from lexicon.revise import load
from motion.game import game, pack, run, size
from motion.native import kernel
from motion.scale import read, selected

WORLD_BASE = 20100000
SESSION_SEED = 781152
N, T = 240, 32


def responses(params, bits, worlds, pictures):
    fn = kernel("probe", "alternatives")
    params = np.ascontiguousarray(params, dtype=np.float64)
    packets = np.ascontiguousarray(pictures, dtype=np.int32)
    if params.shape != (size(bits),) or len(worlds) != len(packets):
        raise ValueError("invalid actor or list")
    n, k = packets.shape
    details = np.empty((n, k, 7), np.int32)
    if fn(bits, params, n, worlds.shape[2], worlds, k, packets, details):
        raise ValueError("response kernel rejected inputs")
    return details


def glyphs(team, k, base=WORLD_BASE):
    rng = Random(705381 * base + team)
    names = []
    while len(names) < k:
        b = rng.getrandbits(15)
        pic = (b << 1) | (1 - b.bit_count() % 2)
        if pic not in names:
            names.append(pic)
    return names


def task(team, j, query, k, base=WORLD_BASE, n=N, side=None):
    # Physical indices follow the sender's *random* private picture order.
    # Neither controller ever sees the array of button positions.
    code = glyphs(team, k, base)
    seed = base + n * j + team
    s = (7, 11, 15)[(team // 24 + j) % 3] if side is None else side
    env = game(seed, s, k, fixed=code)
    env.first, env.second = int(query), (int(query) + 1) % k
    return env


def batch(envs, orders, weights, bits):
    layouts = pack(envs)
    _, records = run(weights, bits, layouts, detail=True)
    scout = records[0, :, 0]
    pictures = np.array([x.images[0] for x in envs])
    found = pictures == scout[:, 6, None]
    present = (scout[:, 0] == 1) & found.any(1)
    observed = found.argmax(1)
    receiver_views = np.array([x.images[1] for x in envs])
    listener_pictures = np.take_along_axis(receiver_views, np.argsort(orders, axis=1), axis=1)
    outcomes = responses(weights, bits, layouts, listener_pictures)
    return observed, present, outcomes[:, :, :4]


def prepare(
    n=N,
    t=T,
    k=4,
    base=WORLD_BASE,
    session_seed=SESSION_SEED,
    bits=2,
    seed=None,
    side=None,
    session=None,
):
    if seed is None:
        seed = selected(bits)
    weights = read(bits, seed)["weights"]
    data = sessions(n, t, k, session_seed) if session is None else session
    if data.dictionary.shape != (n, t, k):
        raise ValueError("session shape mismatch")
    records = []
    for j in range(t):
        rooms = [task(i, j, q, k, base, n, side) for i, q in enumerate(data.query[:, j])]
        records.append(batch(rooms, data.dictionary[:, j].numpy(), weights, bits))
    obs, present, detail = (torch.from_numpy(np.stack(v, 1)) for v in zip(*records))
    outcomes = detail[:, :, :, [0, 1, 3]].bool()
    session = replace(data, observed=obs, present=present, outcomes=outcomes)
    target = data.dictionary.gather(2, data.query[:, :, None]).squeeze(2)
    rows = torch.arange(n)[:, None]
    rounds = torch.arange(t)[None]
    summary = dict(
        n=n,
        t=t,
        k=k,
        world_base=base,
        session_seed=session_seed,
        actor_seed=seed,
        bits=bits,
        parameters=len(weights),
        sent=present.double().mean().item(),
        informed=(present & (obs == data.query)).double().mean().item(),
        perfect_choice=(present & outcomes[rows, rounds, target, 0]).double().mean().item(),
        attempts=outcomes[:, :, :, 2].double().mean().item(),
    )
    return session, summary


def contrast(diffs):
    # Rows are independent team histories, shared across model seeds.
    per_team = torch.stack(diffs).mean(0).numpy()
    rng = np.random.default_rng(431042)
    boot = np.concatenate(
        [rng.choice(per_team, size=(500, len(per_team))).mean(1) for _ in range(40)]
    )
    return dict(estimate=per_team.mean().item(), ci=np.quantile(boot, [0.025, 0.975]).tolist())


def evaluate(n=N):
    start = monotonic()
    data, report = prepare(n=n)
    print(report, round(monotonic() - start, 1), flush=True)
    rows = []
    trial = {}
    for name, drift, s, ctl, b in conditions(physical=True):
        net = load(name, s, drift)
        row, scores = play(net, data, ctl, b)
        rows.append(dict(name=name, drift=drift, seed=s, control=ctl, bits=b, **row))
        if drift and name == "error" and b is None:
            trial[s, ctl] = scores[:, -8:].mean(1)
        if s == 0:
            print(name, drift, ctl, b, round(row["rate"], 3), round(row["last8"], 3), flush=True)
    report["primary"] = contrast([trial[s, "both"] - trial[s, "shuffle"] for s in range(5)])
    report["records"] = rows
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=N)
    p.add_argument("--output", default="embodied.json")
    args = p.parse_args()
    result = evaluate(args.n)
    print(result["primary"])
    (ROOT / args.output).write_text(json.dumps(result, indent=2) + "\n")
