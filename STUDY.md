# How small can a useful learning agent be?

[Explore the recovery curves](study.html) · [Watch the mazes](field.html) · [Try the one-bit language model](meaning.html) · [Read the standalone C controller](pocket/README.md) · [Reproduce the study](REPRODUCE.md)

**Two small networks can learn to coordinate while they explore unfamiliar places.** The smallest design in this study to clear a chosen recovery target has **17 learned numbers shared across the two agents**. It sends one of four signals, gets one bit of feedback and adapts by rewriting memory. The learned numbers stay fixed.

A separate next-token experiment went smaller still. **Six numbers and one bit of memory** were enough to interpret a stranger's signal when the only ambiguity was whether to follow or avoid it. This second model is a recurrent language model over six events. The 17-weight maze controller is a local neural policy. Neither understands English.

## What counts as success?

Two strangers start in different, newly generated mazes. There are four switches in each. The first agent has to find the working switch and reach the exit. It can then send a two-bit signal. The second agent gets **one press** and must reach its own exit. A point requires both escapes.

The agents see different sets of 16-pixel pictures. They have no shared picture names, map, naming lesson or dictionary. Each builds a private list as pictures become available. The only common feedback after the listener presses is whether the gate opened. The pair gets 64 rounds with new mazes each time. On round 33, all four correspondences change without warning.

I used **at least 90% joint success on rounds 57–64** as an engineering target for recovery, defined in the [smaller-network plan](motion/SMALLER.md). That deliberately gives the pair 24 trials to recover before scoring the final eight. Success across the entire interaction answers a different question. None of these deployments reached 90% over the whole 64 rounds.

## The smallest design that crossed the target

We chose each deployment by its physical validation score among the first ten training runs. Then we [tested the boundary](motion/BOUNDARY.md) on 3,840 fresh team histories, or 245,760 rounds per model. Each pair saw the same sequence of tasks under each condition. The larger test includes both the original floating-point networks and their decoded compact files.

| Shared weights | Mark bits per tile | Packed size | Packed, all 64 | Packed, final 8 | Floating point, final 8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [14](binary/compact-14.bin) | 0 | 8 bytes | 69.97% | 88.64% | 88.82% |
| [17](binary/compact-17.bin) | 1 | **10 bytes** | **75.86%** | **94.92%** | **95.19%** |
| [22](binary/compact-22.bin) | 2 | 15 bytes | 78.18% | 97.64% | 97.95% |

The packed 17-weight team won **186,428 of 245,760** rounds overall and **29,158 of 30,720** in the final eight. The 95% bootstrap intervals were 75.54–76.17% and 94.62–95.21%. The pair completed all eight final rounds in 2,653 of 3,840 histories. Full [results](motion/boundary.json) and [individual outcomes](motion/boundary_trials.npz) are included.

A strong comparison simply suppresses backward movement unless necessary. It keeps the same learned press and communication system. The 14-weight network with no tile marks beat this baseline by only 0.18 percentage points before packing, with a paired interval spanning zero. The packed 17-weight controller gained 6.27 points, with a 95% interval of 5.87–6.67 points.

These intervals resample whole histories for fixed models. To check training variability we separately [evaluated every run](motion/smaller.json) on 480 fresh histories. Among the 20 independently trained physical policies per size, **0/20, 18/20 and 20/20** passed the late target for 14, 17 and 22 weights respectively. They all reuse the same six communication coefficients. This is evidence for an attainable size in a particular family. We did not rule out all smaller designs.

### How long does learning take?

The packed 17-weight results in eight-round blocks make the cost of starting over visible.

| 1–8 | 9–16 | 17–24 | 25–32 | **33–40** | 41–48 | 49–56 | 57–64 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44.0% | 78.9% | 91.9% | 95.3% | **35.9%** | 75.1% | 90.8% | 94.9% |

On round 32 the pair succeeded 95.70% of the time. On round 33 it succeeded **only 3 times in 3,840 attempts**. A well-learned convention is actively misleading when every meaning changes. The population score first rose back above 90% on the 21st round after the change. The 22-weight pair did so on the 18th. The 14-weight pair never got there during that second block. [Change the target and scoring window](study.html) to see when the conclusion about size changes.

The pair has to discover which private picture to associate with each signal. Both agents maintain a 4×4 table of possible pairings. A single learned threshold neuron updates all 16 cells. After success it reserves one choice for that input. When a previously reserved choice fails, it reopens the table. The program supplies the observation that the chosen column had only one possible row remaining. [The exact learned update and how it was found](FIELD.md) explain why this single observation matters.

To watch the reset, open [the live maze experiment](field.html), select the 17-weight model and compare the tables before and after the hidden change. The lab can also silence the scout, scramble messages, suppress updates and hide the commitment observation. Its default 40-weight demonstration uses a larger, separately trained controller.

### What breaks it?

In a [separate 480-team test](motion/robustness.json), the same packed policy faced matched interventions. The last two rows flip picture bits independently per switch and room. The privacy and capacity of the picture lists stay the same throughout.

| Condition | All 64 | Final 8 |
| --- | ---: | ---: |
| Fixed meanings | 87.49% | 96.48% |
| One complete change | 76.53% | 95.44% |
| Swap only two meanings | 76.89% | 95.44% |
| Change every 16 rounds | 55.95% | 72.40% |
| Change every 8 rounds | 35.10% | 34.58% |
| Scramble signals each round | 24.13% | 23.39% |
| Disable acknowledgement updates | 23.86% | 24.01% |
| Hide the commitment observation | 39.53% | **0.05%** |
| Disable tile marks | 70.33% | 88.75% |
| Flip 5% of acknowledgements | 62.72% | 72.71% |
| Flip 1% of picture bits | 33.16% | 35.08% |
| Flip 5% of picture bits | **3.59%** | 2.37% |

Exact recognition is fragile. Different noisy views of one switch can occupy multiple catalogue slots. When either list is full, a new picture can fail to acquire an address. This explains how a pair can do worse than guessing. Generalization to unfamiliar maze shapes is also uneven. The [movement study](MOTION.md) isolates navigation, distinguishes visiting a switch from testing it and measures how many remaining errors a perfect signal could fix.

## Where the other intelligence lives

The 17 coefficients divide into five for motion and marking, four for the press decision, two for retaining a picture and six for updating associations. They were learned in separate searches using scalar rewards. The compact representation rounds movement preferences and preserves the discrete threshold decisions. The system also depends on supplied machinery.

- The [C implementation](pocket/agent.h) uses 14 bytes of private state per agent on this build. Most of that stores the pictures. The shared ten bytes and two agent states total 38 bytes **before** counting tile marks, code, stack, heading, random draws and the simulated world.
- The environment supplies legal moves, local tile memory, exact picture matching, a similarity measurement and a fixed message interface. The program supplies catalogue allocation, table addressing, the column test and how to resolve ties. The agents have a fixed number of possible meanings.
- The software and training effort matter. One physical search alone evaluates 72 candidates on 54 tasks for each of 1,200 generations, in addition to validation. The small deployment did not imply cheap discovery.

One hard limit does follow from the protocol. Fix both agents' histories, the listener's world and its random draws. With one press, a given message can succeed for at most one of four equally likely current targets. Two distinct messages therefore allow at most 50% success and three at most 75%. Silence cannot score in this task. Four messages are necessary to clear 90% without another information channel. That lower bound concerns communication, not parameter count.

## What this says about language models

| Question | Evidence |
| --- | --- |
| Can the model discover whether a signal means follow or avoid? | A [six-weight recurrent next-token model](meaning.html) reached the exact 84.375% decision optimum with one bit of state in 20/20 runs. Some messages are absent, and the first informative trial requires guessing. |
| Can it learn a four-word dictionary? | A 19,008-parameter causal Transformer reached 66.9% overall on held-out dictionaries. A 17-weight outcome predictor with a supplied addressable table reached 90.6% in a separate 32-trial test. Different horizons and memory structures limit direct comparisons. |
| Can it understand a new combination of familiar parts? | Two agents sharing 59 learned weights achieved 98.79% on new two-part commands after 48 practice interactions. The structure of the two-part grammar and picture lists were supplied. Destroying the structure broke transfer. |
| How small can coherent English be? | The [TinyStories study](https://arxiv.org/abs/2305.07759) reports coherent short stories from models below ten million parameters trained on restricted text. The maze work cannot establish a minimum for conversation, reasoning across domains or general intelligence. |

The [language report](MODELS.md) covers the exact solver, training controls, changes of partner, full next-token decoders and compound commands. Try **Use ±0.5** in the [one-bit lab](meaning.html). A seven-weight model that cannot change its mind at ±1 starts adapting again without adding any bits.

The most useful next design question is which assumptions the agent can afford to lose. Two experiments suggest where to spend the next increment of capacity. The picture catalogue clearly needs to recognize familiar objects through noise. And [distinguishing a rejected switch from one merely passed](MOTION.md) proved consequential. On a separate five-escape task, a hand-designed failure flag per switch raised the packed physical policy from 87.76% to 100% on 1,152 small cases. Even without extra storage, waiting to mark a switch until trying it reached 99.83%. Those tests used direct picture messages. Learning a code between two private picture lists remains harder.
