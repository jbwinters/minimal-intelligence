# Switchboard 03 · Seeing, remembering and naming

[Open the interactive signal lab](signals.html) · [Previous experiment](SYMBOLIC.md)

A scout and a listener can learn a useful code without sharing the names of objects. Across 256 fresh worlds and three training seeds, four symbols per report let them complete **767 of 768** clean trials. The entire pair uses **658 distinct learned parameters**. The main limitation is how much the agents can assume about each other's view of the world.

**Try the lab.** The first example fails with one symbol and succeeds with two. Turn on 5% pixel flips and try again. **Show a collision** opens the lone four-symbol failure in the first communication study. The two different patterns `6E9C` and `2AD8` both produce `2 1 4 5` with training seed 1. The lab runs the learned encoders and decoders on your chosen target. The maze results below are separate closed-loop evaluations.

## 1. Replace the color IDs

[Vision](vision.py) receives aligned pairs of binary pixels. A shared two-input, four-hidden-unit network with a scalar output scores each pair. Summing the responses scores a pattern pair. Training only asks which of four example images matches a query or whether none does. The input domain at one pixel has just four possible pairs, so evaluation can tabulate the model's four responses exactly up to floating-point rounding.

The matcher trains on 4×4 images with even parity. The clean test patterns have odd parity and are sampled without replacement. This excludes every clean 4×4 test pattern from training. The main matcher trains without noise. Larger test images also use different resolutions. Corrupted test observations can overlap the training distribution.

[Visual memory](visual_world.py) stores a shuffled lesson and a chronological log of switch images, outcomes, received messages and room changes. The scout and listener each see their own lesson order. Each lookup compares the observation with the examples. Each press is assigned to the highest-scoring example when the log is replayed. The controller recomputes temporary GRU states per example from the log.

This removes the environment-provided color address and the *persistent* state vector per color. The design still uses one example per object, a supplied best-match operation and temporarily aligned rows. Retrieval and replay cost more computation than the [original controller](brain.py). Memory grows with history. A fully unstructured agent with fixed-size memory remains an open experiment.

Each full trial uses eight switches and four 15×15 mazes. A scout discovers a working switch, escapes and reports it. A fresh listener must escape another maze with one press. In paired branches of a third maze the scout must remember the old rule or try the old switch, encounter failure, find the replacement and change its message. A fresh listener then has one press in the fourth maze. The two branches share the same state and observations until their first press. Tile types, localization, pressure feedback and the known-terrain breadth-first planner remain supplied. Only the switch faces are images.

### Shared names and noisy sensors

Each lesson and each maze has independently corrupted copies of the same underlying patterns. Every pixel flips independently with probability shown. The image at a given location stays fixed for the visit. At every noise setting, we ran 128 world seeds beginning at 523000 for each of three independently trained model pairs. Reusing the world seeds makes these paired comparisons.

| Input | Clean | 5% flips | 10% flips | 20% flips |
|---|---:|---:|---:|---:|
| 4×4 | 100% | 89.3% | 41.1% | 2.9% |
| 6×6 | 100% | 100% | 92.2% | 17.7% |
| 8×8 | 100% | 100% | 100% | 52.6% |

A fixed Hamming-distance matcher scored 42.2%, 93.0% and 100% at 10% noise. The untrained matcher scored 0.5% on clean 4×4 worlds. Larger random patterns contain more independent evidence per object. The resolution gain does not demonstrate better reasoning. Replacing best-match assignment of presses with independent acceptance above a zero threshold scored 0% at 10% noise at all three resolutions. The controller depends strongly on the supplied rule that every press refers to one of the examples.

On clean 4×4 inputs, the 17-parameter learned matcher plus the 561-parameter controller scored 384/384. With no shared word delivered, the first listener escaped 14.1% of the time. A rotated dictionary gave 0%. Using local footprint counts in place of mapped routes also gave 384/384 complete trials on clean 4×4 inputs.

[Visual study code](vision_benchmark.py) · [Seed 0](vision-results-0.json) · [Seed 1](vision-results-1.json) · [Seed 2](vision-results-2.json)

## 2. Remove the shared dictionary

Each agent privately numbers images in the order it saw them. The scout uses its private choice to retrieve its own image. The listener sees only integer symbols from 0 through 7. It identifies a local pattern and uses its own name for that pattern. The two private orderings are independently shuffled.

[Channel training](channel.py) assigns 40 weights and biases each to a sender and a separate recipient. A training round gives the sender one four-pixel row and the recipient eight candidate rows. Both networks optimize the exact expected reward for selecting the correct candidate by summing over all possible messages and choices. There are no prescribed symbol meanings. The full 4×4 transmission scheme is supplied. The sender repeats the learned mapping on successive rows, and the listener adds log scores for the received symbols. Single rows span only 16 possible inputs, so this is a finite coordination game. No English, syntax or new sensory categories emerged.

| Symbols per report | First listener | Full trial | Full trial with 5% flips |
|---|---:|---:|---:|
| Silent | 15.2% | 12/768 | 1.6% |
| 1 | 60.4% | 305/768 | 21.4% |
| 2 | 93.6% | 679/768 | 49.1% |
| 3 | 98.8% | 757/768 | 64.8% |
| 4 | 99.9% | 767/768 | 75.5% |

These 256 worlds per seed begin at 604000. Each full trial needs two successful reports. At four symbols, replacing the recipient with one trained in a different pair reduced clean full success to 7.8%. Untrained pairs reached 6.3%. Reusing the old packet after a change gave 0%. A supplied code that transmits three raw bits from each row attained 100% clean and 76.6% noisy. Learning was sufficient to establish a convention. It provided no demonstrated advantage over the simple fixed code.

[Communication study](channel_benchmark.py) · [Seed 0](channel-results-0.json) · [Seed 1](channel-results-1.json) · [Seed 2](channel-results-2.json)

### Why eight symbols can be insufficient for eight objects

Suppose the sender maps each individual pattern to one symbol without looking at the other seven patterns. The receiver deterministically chooses one object per symbol from the same palette on both reports. If only K distinct symbols occur, at most K of eight possible targets can be identified. The fraction of ordered pairs of distinct targets identified correctly is at most K(K−1)/56.

For a uniformly random eight-element subset of the 32,768 odd-parity images, the best partition has eight equal buckets. To see this, hold all but two buckets fixed and condition on the number drawn from their union. Equalizing those two bucket sizes minimizes the probability that all draws from the union fall in just one bucket, by convexity of the binomial coefficient in its upper argument. This maximizes the expected increasing functions of K above.

With A = C(28,672, 8) / C(32,768, 8) and B = C(24,576, 8) / C(32,768, 8), a fixed bucket is occupied with probability 1−A and two specified buckets with probability 1−2A+B. The corresponding population ceilings are **65.64%** for one target and **41.30%** for two. They apply to clean, exact tag identification under the stated assumptions. They are expectations, so a finite sample may exceed them. A sender that considers the whole palette can escape the bound.

## 3. Test a shared convention and a stopping rule

On a fresh 256 worlds starting at 930000, we compared two engineered strategies against the same learned channel.

| Strategy | Clean full success | 5% flips |
|---|---:|---:|
| One learned symbol | 309/768 | 176/768 |
| Two learned symbols | 686/768 | 399/768 |
| Three learned symbols | 759/768 | 536/768 |
| Four learned symbols | 765/768 | 610/768 |
| Stop when the sender predicts a unique answer | 766/768 | 378/768 |
| Send one rank in a shared binary sort order | 768/768 | 160/768 |

The short strategy uses the sender's copy of its trained partner's decoder and stops at the first uniquely correct prefix on its own palette, capped at four. Clean lengths were 798 one-symbol, 640 two-symbol, 89 three-symbol and 9 four-symbol reports. The mean was 1.55 symbols per report. Message termination also carries information. The one-trial difference from fixed length four is too small to claim an advantage in accuracy.

Rank works on identical observations because a shared ordering gives eight unique labels. Noisy views can change that ordering, even when the individual target remains recognizable. The longer descriptive code preserves more information about the pattern itself.

[Context study and bound](context_test.py) · [Seed 0](context-results-0.json) · [Seed 1](context-results-1.json) · [Seed 2](context-results-2.json)

## 4. Can the listener ask for clarification?

A final [dialogue test](dialog.py) used 256 new worlds beginning at 416000 and the same three model pairs. Both ends had a copy of the learned code. The stopping rule was supplied. After each of the first three symbols, continue unless exactly one local candidate would emit this prefix and the decoder picks that candidate. Use the sender's own palette for sender control, or the listener's for listener control. The latter sends a single request bit after each intermediate symbol. Neither endpoint sees the other's palette.

| Strategy | Clean full success | Mean bits | 5% flips full success | Mean bits |
|---|---:|---:|---:|---:|
| Fixed two symbols | 87.2% | 6 | 53.3% | 6 |
| Fixed three symbols | 97.8% | 9 | 72.5% | 9 |
| Fixed four symbols | 99.7% | 12 | 79.6% | 12 |
| Sender controls length | 99.7% | 6.92 | 56.0% | 6.98 |
| Listener requests more | 99.7% | 6.92 | 62.1% | 8.28 |

Each symbol costs three bits. Variable-length reports pay another bit for every continue or stop decision, including termination before the fourth symbol. The fourth ends automatically. Means are per nonempty report. Missing reports remain failures in the task score.

On clean images both adaptive rules matched the fixed four-symbol result at substantially lower mean cost. With noise, the recipient asked more often and recovered some accuracy. But a randomly chosen fixed length of two or three symbols, with the same length used for both reports, would reach an estimated 67.9% at the same 8.28-bit average by linear interpolation. These results give no evidence that the clarification rule improves accuracy per bit under noisy conditions. [Raw dialogue results](dialog.json)

## Accounting and reproduction

The pair shares 561 controller parameters and 17 visual parameters. The two directions of the learned signaling game add 40 parameters each for **658 unique learned scalars** or 2,632 bytes as float32. Separate devices storing their own copies would each need the shared components. This excludes the log, transient state, computation, route search, sensor buffers and map. Eight 4×4 images alone have 128 bits of pixel payload per private lesson. This establishes a sufficient size under those assumptions. It does not establish a minimum.

Run these commands from the project root after [setting up Python](REPRODUCE.md#setup). The study reuses the three varied width-5 checkpoints. Seeds were launched separately for the paired evaluations.

```sh
PYTHON=${PYTHON:-python3}
"$PYTHON" -B vision.py
"$PYTHON" -B channel.py
for seed in 0 1 2
do
  "$PYTHON" -B vision_benchmark.py --seeds "$seed"
  "$PYTHON" -B channel_benchmark.py --seeds "$seed"
  "$PYTHON" -B context_test.py --seeds "$seed"
done
"$PYTHON" -B dialog.py
"$PYTHON" -B signals_export.py
"$PYTHON" -B -m unittest -v test_vision test_agent
```

Open [signals.html](signals.html) alongside [signals-data.js](signals-data.js) for local use. The optional browser check compares 2,880 combinations of world, sensor condition, training seed, recipient, transmission strategy and target to Python. The [browser suite](REPRODUCE.md#browser-checks) runs this comparison with `test-signals.cjs`.
