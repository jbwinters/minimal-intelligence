# Switchboard — Two agents, four signals, 17 weights

[Read the study](STUDY.md) · [Try the demos](#try-it-offline) · [C controller](pocket/README.md) · [Reproduce the results](REPRODUCE.md)

How small can a neural network be and still explore an unfamiliar maze, communicate what it finds and adapt when the rules change?

In this experiment, two agents share **17 learned weights packed into 10 bytes**. They start in separate mazes with different pictures on their switches. The scout finds the working switch and sends one of four signals. The listener gets one press. Both must escape to score a point.

The pair gets a new set of mazes each round. On round 33, all four switch pairings change without warning. The agents have to learn what the signals mean all over again. They update their memories while the weights stay fixed.

![The packed 17-weight pair escapes about 96% of the time just before the change, drops to nearly zero on round 33, and recovers to about 95% by the end.](field/recovery.svg)

## What fits in ten bytes?

The file holds the learned movement, switch and communication rules. In the [C implementation](pocket/README.md), **each agent also uses 14 bytes of state**, plus one writable bit per tile in its maze. The simulator supplies local observations, legal moves, feedback and randomness. The program and simulator take additional space.

We chose a target of 90% joint escapes over the final eight rounds. After selecting one model per size on validation data, we tested each packed model on the same 3,840 fresh team histories.

| Shared weights | Packed size | All 64 rounds | Final 8 rounds |
| ---: | ---: | ---: | ---: |
| [14](binary/compact-14.bin) | 8 bytes | 69.97% | 88.64% |
| [17](binary/compact-17.bin) | 10 bytes | **75.86%** | **94.92%** |
| [22](binary/compact-22.bin) | 15 bytes | 78.18% | 97.64% |

Seventeen was the smallest design **tested here** to meet the target. The [study](STUDY.md) covers training variability, movement baselines and failure cases. The [raw outcomes](motion/boundary_trials.npz) include every round.

The [language modeling experiments](MODELS.md) ask a narrower question. A six-weight recurrent model with one bit of memory learns whether to follow or avoid a signal in a six-event vocabulary. Both tasks use highly structured worlds and small vocabularies. They leave the minimum size for open-ended language unresolved.

## Try it offline

After cloning or downloading the repository, open any of these files directly in a browser. Each works on its own.

- [study.html](study.html) compares the three packed models round by round.
- [field.html](field.html) runs both agents in new mazes. Watch what they do after the pairings change.
- [meaning.html](meaning.html) lets you change a sequence of events and inspect the next-token predictions.

For a standalone example, compile [pocket/demo.c](pocket/demo.c) with a C11 compiler from the project root.

```sh
export TMPDIR="$HOME/scratch/minimal-intelligence-motion"
mkdir -p "$TMPDIR"
cc -std=c11 -O2 pocket/demo.c -lm -o "$TMPDIR/pocket-demo"
"$TMPDIR/pocket-demo"
```

## Reproduce or extend the study

The [reproduction guide](REPRODUCE.md) covers setup, tests, rebuilding the demos and retraining. Checkpoints and evaluation records are included. Use `sh run-study.sh --help` to list the available commands. Run `sh run-study.sh verify` with GNU `sha256sum` to check the saved results without installing Python.

| Question | Notes | Code |
| --- | --- | --- |
| How do local decisions produce exploration? | [Movement](MOTION.md) | [motion/](motion/) |
| How do strangers agree on a code? | [Communication](FIELD.md) | [binary/](binary/), [lexicon/](lexicon/) |
| How far does next-token prediction transfer? | [Language models](MODELS.md) | [meaning/](meaning/), [decoder/](decoder/), [phrases/](phrases/) |
| Where did the task start? | [Symbolic agents](SYMBOLIC.md), [visual memory](VISION.md) | [Original replay](index.html), [signal lab](signals.html) |

## License

[MIT](LICENSE) © 2026 Josh Winters
