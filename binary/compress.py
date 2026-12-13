"""Pack weights. Preserve discrete decisions while approximating stochastic logits."""

import json
from itertools import product

import numpy as np
import torch

from binary.contact import Team
from binary.packing import CoefficientOverflow, decode_weights, encode_weights
from binary.pool import selected as gate
from binary.replicate import replay
from binary.search import ROOT
from motion.game import size
from motion.scale import read, selected
from motion.walk import dim


def features(b, press):
    """Scaled by eight. Signed Hamming similarity at 16 pixels is a multiple of 1/8."""
    choices = [0, 8] if press else [-8, 0, 8]
    suffixes = list(product((0, 8), repeat=b)) if press else [()]
    return np.array(
        [
            [8, h, s, o, *m]
            for h in (0, 8)
            for s in (range(-8, 9) if h else [0])
            for o in choices
            for m in suffixes
        ],
        np.int32,
    )


def synthesize(w, x):
    """Integer linear threshold with exactly the same decisions on the sensor grid.

    For each choice of other coefficients, solve simultaneous intervals for
    the two possible intercepts depending on bit 1. Require strict positivity
    for a 1 and allow ties for a 0.
    """
    want = x @ np.asarray(w) > 0
    d = x.shape[1] - 2
    if d == 0:
        pairs = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
        return min(
            [p for p in pairs if np.array_equal(x @ p > 0, want)], key=lambda p: sum(map(abs, p))
        )
    for bound in (1, 3, 5, 7, 10, 15, 20, 31):
        base = 2 * bound + 1
        powers = base ** np.arange(d - 1, -1, -1)
        for start in range(0, base**d, 2048):
            ns = np.arange(start, min(base**d, start + 2048))
            coeff = ((ns[:, None] // powers) % base - bound).astype(np.int32)
            dot = coeff @ x[:, 2:].T
            # Any integer above q is strictly positive for that row.
            q = (-dot) // 8
            intervals = []
            for h in (0, 8):
                flag = x[:, 1] == h
                lower = 1 + q[:, flag & want].max(1, initial=-2 * bound - 1)
                upper = q[:, flag & ~want].min(1, initial=2 * bound)
                intervals.append((lower, upper))
            (lo, hi), (lo1, hi1) = intervals
            a = np.maximum(np.maximum(lo, -bound), lo1 - bound)
            top = np.minimum(np.minimum(hi, bound), hi1 + bound)
            ok = np.flatnonzero((a <= top) & (lo1 <= hi1))
            if len(ok):
                j = ok[0]
                i = int(a[j])
                v = int(max(lo1[j] - i, -bound))
                result = [i, v, *coeff[j].tolist()]
                if np.array_equal(x @ result > 0, want):
                    return result
                raise AssertionError("integer threshold is not equivalent")
    raise ValueError("no sufficiently small threshold")


def convert(b):
    p = read(b, selected(b))["weights"]
    movement = 4 + 5 * b
    gates = []
    for i in range(b):
        first = movement + i * (b + 1)
        x = np.array([[8, *mask] for mask in product((0, 8), repeat=b)], np.int32)
        gates.extend(synthesize(p[first : first + b + 1], x))
    q = p[dim(b) :]
    gates.extend(synthesize(q[: 4 + b], features(b, True)))
    for j in (4 + b, 8 + b):
        gates.extend(synthesize(q[j : j + 4], features(b, False)))
    shared = gate()
    if shared["prior"] != 1:
        raise ValueError("decoder assumes all-one initialization")
    gates.extend(shared["weights"])
    return p[:movement], gates


def encode(b, width, trained):
    return encode_weights(b, width, trained, compact=False)


def decode(blob):
    return decode_weights(blob, compact=False)


def experiment():
    agents = []
    sizes = []
    for b in (0, 1, 2):
        fitted = convert(b)
        for w in (4, 5, 6, 8):
            try:
                payload = encode(b, w, fitted)
            except CoefficientOverflow:
                continue
            path = ROOT / f"agent-{size(b) + 6}-{w}bit.bin"
            path.write_bytes(payload)
            bits, params, shared = decode(path.read_bytes())
            agent = Team(480, 4, bits, control=f"int{w}")
            agent.params = params
            agent.send.w = shared
            agent.listen.w = shared
            agents.append(agent)
            sizes.append(
                dict(
                    mark_bits=b,
                    width=w,
                    file=path.name,
                    bytes=len(payload),
                    weights=shared + params,
                )
            )
            print(path.name, len(payload), flush=True)
    data = replay(agents)
    data["payloads"] = sizes
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = experiment()
    (ROOT / "packed.json").write_text(json.dumps(result, indent=2) + "\n")
