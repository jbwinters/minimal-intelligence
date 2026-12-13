# Two strangers, four signals

[Open the offline lab](field.html) · [Study overview](STUDY.md) · [Movement and conventions](MOTION.md) · [Language models](MODELS.md) · [Reproduction](REPRODUCE.md)

**Try this first.** Open the single HTML file in a browser. It starts at round 33 of seed 2. Both agents had been succeeding. The same picture now requires a different switch in the other maze. Compare the tables before and after the miss. Select **Hide commitment**, then return to **Normal**. The two conditions have the same prior encounters and random streams. Hiding one derived input traps this team in its old convention.

The lab runs the packed neural policies locally. Its random worlds are generated in JavaScript. The test results below use independent Python-generated worlds and the native rollout engine. The default seed illustrates the behavior and has no role in scoring.

## A complete interaction

A sender sees only its own maze. A receiver starts in another maze. A team shares **weights**, while every piece of mutable state is private.

1. The scout must find a switch that works, press it and physically reach the exit. It can inspect a switch only while standing on it. Its register can retain a picture or stay blank.
2. If the scout escapes with a picture, it looks up the picture in its own catalogue. A new picture fills the next slot. That slot selects a row in the scout's association table. The first available column selects one of four signals.
3. The listener receives that one signal. It selects a row in its own table and chooses a private picture slot. A slot can be empty. The listener builds its own catalogue as it encounters switches, and cannot press until the requested slot has filled. It passes that picture through its learned register gate. The physical policy decides whether to press. The listener is allowed **one press**.
4. Both parties get the same one-bit acknowledgement of whether the listener opened the gate. Each updates just its own table using its own input, choice and the acknowledgement. Neither sees the other's catalogue, choice of physical switch or internal state. A timeout without a press provides no update. A team earns a point only if **both reach their exits**.
5. In the next round each agent has a fresh maze. Pictures and associations persist. Marks and the temporary action register start over. After round 32 we change the hidden correspondence between the two sets of pictures. All four pairings change. No signal announces the change.

The public syllables in the lab label the four possible signal IDs. The agents exchange two bits, plus availability and acknowledgement. They see different 16-pixel pictures. There is no common name for a switch and no advance list in this version. The environment implements picture recognition, allocation of catalogue entries, a supplied comparison between the current pattern and a register, legal turns and the messaging interface. The task fixes the number of objects.

## The exact update behind the result

The six communication coefficients were learned by searching a bounded grid of integer weights using aggregate team reward. A single threshold neuron is applied to **every** cell, on both sides. It reads five bits.

| Input | Meaning |
| --- | --- |
| c | This is the selected column. |
| r | This is the row used for the current observation. |
| a | The listener's press succeeded. |
| h | The cell was available before this update. |
| u | Exactly one cell in the selected column was available. |

Every matrix starts filled with ones. Each update takes the old matrix as input and changes all cells simultaneously.

```text
next = 1 if −1 − c + r − 3a + 5h + 3u > 0, otherwise 0
```

A success with an uncommitted choice rules that column out for other rows. A failure on an uncommitted choice leaves it open for further trials. If a previously reserved choice fails, **every cell becomes available**. A successful reserved choice leaves the table alone. This explanation follows from the learned coefficients. The ability to read a column sum, use an address and break ties by index was supplied. The search did not receive a reset example.

This also explains a subtle behavior. Two people who agree on one word do not need to keep considering it as a candidate for a different meaning. The system can make progress from a single bit of positive evidence, even though it cannot identify the cause of a miss.

### How we arrived at this neuron

1. [Two simultaneous learners](lexicon/cooperation.json) started with 16 real-valued scores each and the shared 25-weight writer from the one-word prediction study. With private picture lists, 1,152 teams and 48 abstract exchanges, success rose from 36.5% over the first eight to 91.6% over the last eight. Re-pairing the trained partners while keeping the relative picture order fixed gave just 24.6% on counterfactual queries. They often learned different codes.
2. In [240 physical teams](lexicon/embodied.json) with the lists supplied, the same architecture reached 81.9% over the last eight of 32 rounds. Shuffling signals independently every round gave 24.8%. The mean paired advantage was 57.0 percentage points, with a 95% bootstrap interval of 53.5–60.5 over team histories after averaging five language seeds. A fixed arbitrary naming protocol was easier to learn and reached 100%. Uniform one-bit rounding of the learned scores failed.
3. [Exhaustive binary search](binary/selection.json) considered 65,536 local four-input update functions with two initial states each. Each shared function was tested on the same 576 histories of 32 trials. A **five-coefficient threshold neuron** tied for the top training reward. On [480 new physical teams](binary/evaluation.json) it reached 99.1% over the final eight. It reserves a column forever. This can converge to a predictable code across different teams that share the same relative ordering. The earlier floating-point partners were much more dependent on their particular histories.
4. After a complete remapping that irreversible policy failed. [Reselecting among the same local functions](binary/changed.json) under changes improved the outcome but left a problem. The unrestricted table chosen for total reward averaged 44.1% on the second block of a fresh abstract test. A [hand-specified contradiction check](binary/repair.json) raised that to 78.0%. A second implementation with one extra bit per cell to record prior successes gave the same aggregate results in these tests.
5. We retained **only the column observation** and searched again. The [bounded grid](binary/pooled.json) of 11⁶ coefficient vectors produced 86,472 distinct truth tables. Testing both initial memory states gave 172,944 possibilities. One rule uniquely maximized total reward on the 576 changing histories. It reached 78.0% over the second block and 99.1% over the final eight on 4,608 independent abstract histories. The previous intervention motivated the feature. This is an engineered inductive bias, even though the update was learned.

For the original irreversible rule on uniform queries, one can check the learning curve independently. With j meanings committed, the next query succeeds on those j meanings or the single next meaning the uncommitted listener is currently trying. Before all meanings are committed, the chance of learning a new one is 1/K. Thus expected accuracy on round t is the expected value of `min(1, (1+B)/K)` where B has distribution Binomial(t−1, 1/K). At K = 4 the first 32 rounds average 81.28% exactly to two decimals. The simulation gave 81.22%. The [formula and simulator](binary/evaluate.py) are independently implemented.

## No-lesson benchmark

[Full results](binary/contact.json) use 240 teams, 64 rounds each, four switches and new mazes of side 7, 11 and 15. The table reports the original motor family with each size's highest validation-fitness checkpoint out of ten. See the [overview](STUDY.md) for the later, more constrained family.

| Unique weights | Marks per tile | First 8 | Last 8 before change | First 8 after | All 32 after | Final 8 | All 64 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 | 0 bits | 38.5% | 88.0% | 32.6% | 68.6% | 88.5% | 69.6% |
| 30 | 1 bit | 43.9% | 96.7% | 36.7% | 75.3% | 95.9% | 76.9% |
| 40 | 2 bits | 45.1% | 99.9% | 38.8% | 78.5% | **99.1%** | **79.5%** |

The selected 40-weight team completed every one of its last eight rounds in 235 of 240 histories. With stable pairings, its last eight were perfect. On 31×31 mazes the post-change mean was 79.3% and the last eight reached 98.2%. With eight alternatives and 64 trials per block, the respective scores were 54.2% and 85.9%. More alternatives increase the time needed to stumble into successful agreements.

| Intervention on the 40-weight pair | All 64 | Final 8 |
| --- | ---: | ---: |
| Ordinary interaction | 79.5% | 99.1% |
| Same signal every time | 24.7% | 24.5% |
| Scramble the signal anew every round | 24.8% | 25.2% |
| No acknowledgement updates | 24.7% | 24.5% |
| Hide whether a choice was already committed | 40.3% | **0%** |
| Flip 5% of the shared acknowledgements | 65.5% | 76.9% |

The commitment ablation kept the same 80.6% first-block score as the intact model. It then failed every single trial in the second block. This isolates the contribution of one input to adaptation on the sampled task.

### Repeatability and selection

A [fresh bank of 480 teams](binary/replication.json) gave the selected 40-weight model **79.41% overall**, 78.26% after the switch and 99.32% over the final eight. A 95% bootstrap interval over team histories was 78.49–80.29% overall and 98.75–99.74% on the last eight. These intervals condition on the trained networks. They do not quantify training uncertainty.

Only **four of the ten** original 40-weight runs exceeded 90% on the final eight. Across all ten the mean was 46.75%. Some motor agents evolved to avoid reported pictures or omit messages. Selection by validation fitness is a meaningful part of the procedure. Quoting just a successful seed would overstate how easy it was to train.

### Perception is a major limitation

Each [sensor test](binary/sensors.json) flips bits independently once per switch per room. A picture remains fixed during one visit. At 5% per-bit noise, the chance of a perfectly preserved 16-bit picture is only about 44%. The two agents can also be comparing two independently corrupted views. With exact matching the catalogue can fill with multiple copies of one underlying switch. That prevents further communication or presses, so scores can fall well below blind guessing.

| Sensor corruption | Exact identity | Accept up to two bit errors | Also use nearest when full |
| --- | ---: | ---: | ---: |
| Clean | 79.4% | 76.9% | 76.9% |
| 1% | 23.0% | 76.0% | 77.0% |
| 5% | **1.45%** | 31.5% | 51.4% |
| 10% | 0.55% | 5.51% | 29.9% |

These are overall rewards on a separate 240-team bank. The more tolerant lookup is supplied. It also confuses some perfectly clean, similar images. This is a useful place to spend more model capacity.

## How small is the actual file?

The curves above use floating-point motor weights. The [compressor](binary/compress.py) replaces each discrete threshold with an integer equivalent on its entire finite input grid. Stochastic movement logits are separately rounded. It is important to preserve decisions. Naive uniform eight-bit rounding of all coefficients changed a critical threshold in the original five-escape game.

| Packed file | Payload including header | All rounds on replication bank | Final 8 |
| --- | ---: | ---: | ---: |
| [22 coefficients, 4 bits](binary/agent-22-4bit.bin) | 12 bytes | 69.76% | 87.99% |
| [30 coefficients, 5 bits](binary/agent-30-5bit.bin) | 20 bytes | 76.82% | 96.88% |
| [40 coefficients, 5 bits](binary/agent-40-5bit.bin) | 26 bytes | 79.50% | 99.30% |

[All packed variants in this table](binary/packed.json) are decoded from their saved files before scoring. The first byte's high nibble gives the coefficient width and the low nibble gives the number of mark bits. The coefficients use little-endian, two's-complement packing. An all-one initial association table and the layer layout are part of the decoder.

The lab also offers the later restricted family. These [compact payloads](motion/boundary.json) set header bit 3 and use bits 0–2 for the mark count. The two 22-weight options have different wiring. One is the original network without marks. The other is the restricted network with two writable bits per tile. See the [ten-byte example](pocket/README.md) for the exact packing and process state.

**The file is only one component.** Each four-switch agent needs 64 bits for four 16-bit catalogue pictures plus occupancy, 16 bits for its association matrix, a temporary 16-bit picture and validity flag, heading and a random stream. The reference implementation uses a 64-bit generator, a numerical tile index in the simulator and additional temporary storage. The 40-weight version also leaves two bits per traversable tile in its current room. A 105-tile maze therefore carries 210 writable bits in the environment alone. The byte-sized examples exclude executable code, this state, the simulator, validation search and training.

A lower bound helps interpret these sizes. For fixed input labels, a deterministic listener that must implement any of the 24 possible bijections perfectly on its next query needs at least 24 distinguishable states somewhere, hence at least five bits in total. If any two assignments share a state, there is at least one query on which the same answer would be wrong for one assignment. The claim assumes fixed labels and perfect recall without further observations. It does not show that our 16-bit table is minimal.
