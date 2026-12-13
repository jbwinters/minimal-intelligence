"""Two frozen learners acquire a shared signaling convention from acknowledgements."""

import json
import time
from dataclasses import dataclass, replace

import torch

from lexicon.change_test import Association
from lexicon.models import ROOT, SPLITS
from lexicon.revise import load


@dataclass
class Sessions:
    query: torch.Tensor  # local identity of the sender's target
    dictionary: torch.Tensor  # evaluator-only sender -> receiver index map
    randomizer: torch.Tensor  # permutations for the corrupted-channel control
    observed: torch.Tensor  # what the sender discovered
    present: torch.Tensor
    outcomes: torch.Tensor | None = None  # [team, round, choice, (escape,open,pressed)]

    def remap(self):
        if self.outcomes is not None:
            raise ValueError("cannot edit physical outcomes")
        changed = self.dictionary.clone()
        half = changed.shape[1] // 2
        changed[:, half:] = (changed[:, half:] + 1) % changed.shape[2]
        return replace(self, dictionary=changed)


def sessions(n, t, k=4, seed=381058):
    rng = torch.Generator().manual_seed(seed)
    query = torch.randint(k, (n, t), generator=rng)
    if k == 4:
        if n % 24:
            raise ValueError("expected complete blocks of permutations")
        maps = SPLITS["all"][torch.arange(n) % 24]
    else:
        maps = torch.rand((n, k), generator=rng).argsort(1)
    dictionary = maps[:, None].expand(n, t, k)
    randomizer = torch.rand((n, t, k), generator=rng).argsort(-1)
    return Sessions(query, dictionary, randomizer, query, torch.ones_like(query, dtype=torch.bool))


def probes(sender, receiver, mapping, control):
    n, k = mapping.shape
    possible = torch.arange(k).expand(n, k)
    sent = sender.state.argmax(-1)
    if control == "fixed":
        sent = possible
    elif control == "constant":
        sent = torch.zeros_like(possible)
    interpreted = receiver.state.argmax(-1)
    response = interpreted.gather(1, sent)
    hits = response == mapping
    # Re-pair within a dictionary class. Relative object order stays fixed
    # while the partner's previous sequence of interactions changes.
    valid = k == 4 and n >= 48 and torch.equal(mapping, mapping.roll(24, 0))
    crossed = interpreted.roll(24, 0).gather(1, sent) == mapping if valid else None
    return dict(
        complete=hits.all(1).double().mean().item(),
        use_all_words=(sent.sort(1).values == possible).all(1).double().mean().item(),
        direct_probe=hits.double().mean().item(),
        crossed=crossed.double().mean().item() if valid else None,
    )


@torch.inference_mode()
def play(
    net,
    data,
    control="both",
    bits=None,
    partner=None,
    trace=None,
    factory=Association,
    feedback_noise=None,
    replace_receiver=False,
):
    n, t, k = data.dictionary.shape
    rows = torch.arange(n)
    sender = factory(net, n, k, bits)
    receiver = factory(partner if partner is not None else net, n, k, bits)
    if control in ("new", "remap"):
        data = data.remap()
    scores, opens, pressed = [], [], []
    for j in range(t):
        if (control == "new" or replace_receiver) and j == t // 2:
            receiver = factory(partner if partner is not None else net, n, k, bits)
        query = data.observed[:, j]
        present = data.present[:, j]
        # The two agents each see just their own input, proposed output
        # and, after the attempt, the receiver's binary feedback.
        symbol = sender.choose(query)
        if control == "fixed":
            symbol = query
        if control == "constant":
            symbol = torch.zeros_like(query)
        delivered = data.randomizer[rows, j, symbol] if control == "shuffle" else symbol
        choice = receiver.choose(delivered)
        if data.outcomes is None:
            target = data.dictionary[rows, j, data.query[:, j]]
            success = choice == target
            escaped = success
            valid = present
        else:
            escaped, success, attempted = data.outcomes[rows, j, choice].T
            valid = attempted & present
        ack = success if feedback_noise is None else success ^ feedback_noise[:, j]
        if control not in ("only_listener", "neither", "fixed", "constant"):
            sender.update(query, symbol, ack, valid)
        if control not in ("only_speaker", "neither"):
            receiver.update(delivered, choice, ack, valid)
        scores.append(present & escaped)
        opens.append(present & success)
        pressed.append(valid)
        if trace is not None:
            trace.append(
                dict(
                    query=int(query[0]),
                    symbol=int(symbol[0]),
                    delivered=int(delivered[0]),
                    choice=int(choice[0]),
                    opened=bool(success[0]),
                    escaped=bool(escaped[0]),
                    present=bool(present[0]),
                    feedback=bool(valid[0]),
                    sender=sender.state[0].tolist(),
                    receiver=receiver.state[0].tolist(),
                )
            )
    scores = torch.stack(scores, 1).double()
    stats = dict(
        rate=scores.mean().item(),
        last8=scores[:, -8:].mean().item(),
        first8=scores[:, :8].mean().item(),
        by_trial=scores.mean(0).tolist(),
        feedback=torch.stack(pressed, 1).double().mean().item(),
        opened=torch.stack(opens, 1).double().mean().item(),
        **probes(sender, receiver, data.dictionary[:, -1], control),
    )
    return stats, scores


ARMS = (
    "both",
    "fixed",
    "constant",
    "shuffle",
    "only_listener",
    "only_speaker",
    "neither",
    "new",
    "remap",
)


def conditions(physical=False):
    for name in ("pair", "error"):
        for drift in (False, True):
            for s in range(5):
                yield name, drift, s, "both", None
    for s in range(5):
        for ctl in ARMS[1:]:
            if not (physical and ctl in ("new", "remap")):
                yield "error", True, s, ctl, None
        for b in (1, 2, 3, 4, 8):
            yield "error", True, s, "both", b


def experiment():
    n, t = 1152, 48
    batch = sessions(n, t)
    results = []
    start = time.monotonic()
    for name, drift, s, ctl, b in conditions():
        net = load(name, s, drift)
        row, _ = play(net, batch, ctl, b)
        results.append(dict(name=name, drift=drift, seed=s, control=ctl, bits=b, **row))
        if s == 0:
            print(
                name,
                drift,
                ctl,
                b,
                round(row["rate"], 4),
                round(row["last8"], 4),
                round(row["complete"], 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    # Check collaboration across independently trained weights.
    for s in range(5):
        net = load("error", s, True)
        partner = load("error", (s + 1) % 5, True)
        row, _ = play(net, batch, partner=partner)
        results.append(
            dict(name="error", drift=True, seed=s, control="other_seed", bits=None, **row)
        )
    large = []
    for k in (2, 4, 6, 8, 12, 16):
        env = sessions(240, 12 * k, k, 381390)
        for s in range(5):
            net = load("error", s, True)
            for ctl in ("fixed", "both"):
                row, _ = play(net, env, ctl)
                large.append(dict(k=k, seed=s, control=ctl, **row))
    return dict(n=n, t=t, records=results, larger=large, large_n=240)


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = experiment()
    (ROOT / "cooperation.json").write_text(json.dumps(result, indent=2) + "\n")
