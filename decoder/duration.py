"""Continue the exact short-run checkpoints on further random logged experience."""

import argparse
import json
import math
from time import monotonic

import torch
from torch.nn import functional as F

from decoder.evaluate import outcome_logits, play, worlds
from decoder.model import LENGTH, ROOT, SEEDS, STEPS, load
from lexicon.models import YES, logs

SAVE = ROOT / "duration"
MODES = ("event", "stream", "focus")
WIDTHS = (8, 16, 32)
TIMES = (3200, 6400, 9600, 16000)
COUNT = 240


def configs():
    # Rotate formats across workers so the longer stream runs are distributed.
    return [
        (MODES[(i + j + s) % 3], d, s)
        for s in SEEDS
        for j, d in enumerate(WIDTHS)
        for i in range(3)
    ]


def path(mode, d, s):
    return SAVE / f"{mode}-{d}-{s}.json"


@torch.inference_mode()
def assess(net):
    net.eval()
    result = {}
    for kind in ("seen", "novel"):
        result[kind] = play(net, worlds(kind, COUNT, seed=753368))
        seq = logs(torch.Generator().manual_seed(994980), COUNT, LENGTH, kind)
        logits = outcome_logits(net, seq)
        label = (seq[:, :, 2] == YES).float()
        result[kind]["feedback_bits"] = F.binary_cross_entropy_with_logits(
            logits, label
        ).item() / math.log(2)
    return result


def train(mode, d, s, start):
    net = load("stream" if mode == "focus" else mode, d, s)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001, betas=(0.9, 0.98))
    rng = torch.Generator().manual_seed(98434 + s)
    for _ in range(STEPS):
        logs(rng)
    first = assess(net)
    rows = [dict(updates=STEPS, **first)]
    # A local continuation file allows resumption without reusing any samples.
    p = path(mode, d, s)
    pending = p.with_suffix(".pending")
    backup = p.with_suffix(".progress")
    if backup.exists():
        block = torch.load(backup, map_location="cpu", weights_only=True)
        rows = block["rows"]
        net.load_state_dict(block["net"])
        opt.load_state_dict(block["opt"])
        rng.set_state(block["state"])
    horizon = TIMES[-1] - STEPS
    base = 0.004 * math.sqrt(8 / d)
    net.train()
    recent = 0.0
    for i in range(rows[-1]["updates"] - STEPS, horizon):
        warm = min(1.0, (i + 1) / 100)
        step = max(0.0, (i / horizon - 0.65) / 0.35)
        opt.param_groups[0]["lr"] = base * warm * (0.55 + 0.45 * math.cos(math.pi * step))
        batch = logs(rng)
        if mode == "focus":
            y = (batch[:, :, 2] == YES).float()
            loss = F.binary_cross_entropy_with_logits(outcome_logits(net, batch), y)
        else:
            loss = net.loss(batch)
        recent += loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        it = i + 1 + STEPS
        if it in TIMES:
            row = dict(updates=it, training=recent / (it - rows[-1]["updates"]), **assess(net))
            rows.append(row)
            recent = 0.0
            net.train()
            torch.save(
                dict(net=net.state_dict(), opt=opt.state_dict(), state=rng.get_state(), rows=rows),
                pending,
            )
            pending.replace(backup)
            print(
                mode,
                d,
                s,
                it,
                round(row["seen"]["rate"], 4),
                round(row["novel"]["rate"], 4),
                round(monotonic() - start, 1),
                flush=True,
            )
    torch.save(net.state_dict(), p.with_suffix(".pt"))
    pending.write_text(json.dumps(dict(mode=mode, d=d, seed=s, count=COUNT, rows=rows)) + "\n")
    pending.replace(p)
    backup.unlink(missing_ok=True)


def collect():
    results = [json.loads(path(*cfg).read_text()) for cfg in configs()]
    (ROOT / "duration.json").write_text(json.dumps(results, indent=2) + "\n")
    for mode in MODES:
        for d in WIDTHS:
            group = [r for r in results if r["mode"] == mode and r["d"] == d]
            print(
                mode,
                d,
                [
                    [
                        round(sum(r["rows"][i][kind]["rate"] for r in group) / len(group), 4)
                        for kind in ("seen", "novel")
                    ]
                    for i in range(len(TIMES))
                ],
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    start = monotonic()
    SAVE.mkdir(exist_ok=True)
    if args.collect:
        collect()
    else:
        for cfg in configs()[args.worker :: args.workers]:
            if not path(*cfg).exists():
                train(*cfg, start)
