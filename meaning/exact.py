"""Exact in expectation over worlds, up to floating-point arithmetic."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REL = ("match", "different", "absent")


def tables(ids):
    # The lowest 6 bits decide whether to press at this relation and state.
    # The next 12 bits decide the next state for each relation and outcome.
    bits = ((ids[:, None] >> np.arange(18)) & 1).astype(float)
    return bits[:, :6].reshape(-1, 2, 3), bits[:, 6:].reshape(-1, 2, 3, 2)


def expected(ids, flip=0.0, noise=0.0, visible=0.75, length=16):
    """Both candidates are encountered once in uniformly random order.
    Refusing both gives zero and leaves memory unchanged. No action can
    improve the information over trying a candidate when there is a cue.
    """
    take, update = tables(ids)
    policy = take.copy()
    policy[:, :, 0] *= visible * (1 - 0.5 * take[:, :, 1])
    policy[:, :, 1] *= visible * (1 - 0.5 * take[:, :, 0])
    policy[:, :, 2] *= 1 - visible
    transition = np.zeros((len(ids), 2, 2))
    pay = np.zeros_like(transition)
    for s in range(2):
        # s=0: match is correct. Absent trials are independent fair choices.
        win = np.array([1 - s, s, 0.5])
        feedback = win * (1 - noise) + (1 - win) * noise
        keep = 1 - policy.sum(-1)
        transition[:, :, s] = (
            policy * (update[:, :, :, 0] * feedback + update[:, :, :, 1] * (1 - feedback))
        ).sum(-1)
        transition[:, 1, s] += keep[:, 1]
        pay[:, :, s] = (policy * win).sum(-1)
    # mass[h,sign] for each controller. The sign marginal stays uniform.
    state1 = np.zeros((len(ids), 2))
    total = np.zeros(len(ids))
    for _ in range(length):
        state0 = 0.5 - state1
        total += (state1 * pay[:, 1] + state0 * pay[:, 0]).sum(1)
        before = state1 * transition[:, 1] + state0 * transition[:, 0]
        state1 = (1 - flip) * before + flip * before[:, ::-1]
    return total / length


def stable_limit(length, visible):
    return 0.5 + visible / 2 - (1 - (1 - visible) ** length) / (2 * length)


def enumerate_rules(flip, noise):
    values = np.concatenate(
        [expected(np.arange(i, i + 8192), flip, noise) for i in range(0, 1 << 18, 8192)]
    )
    zero = values[:8]  # never write. Only 3 action bits reachable.
    opt = np.flatnonzero(values >= values.max() - 1e-11)
    take, update = tables(opt[:1])
    return dict(
        flip=flip,
        noise=noise,
        total=len(values),
        stateless=float(zero.max()),
        best=float(values.max()),
        tied=len(opt),
        example=int(opt[0]),
        actions=take[0].astype(int).tolist(),
        update=update[0].astype(int).tolist(),
        goals_above_75pct=int((values > 0.75).sum()),
    )


if __name__ == "__main__":
    rows = [enumerate_rules(*v) for v in [(0.0, 0.0), (0.05, 0.10)]]
    assert abs(rows[0]["best"] - stable_limit(16, 0.75)) < 1e-10
    print(rows)
    (ROOT / "exact.json").write_text(json.dumps(rows, indent=2) + "\n")
