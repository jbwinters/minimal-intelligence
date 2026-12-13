# What fits in a tiny language model?

[Try the six-weight model](meaning.html) · [Study overview](STUDY.md) · [Physical agents](FIELD.md) · [Reproduce](REPRODUCE.md)

A language model can be tiny when its alphabet already describes the important events. A **six-parameter recurrent model with one bit of changing state** learned to interpret a stranger's signal. All 20 training runs reached the exact optimum after rounding their memory to one bit. A change in how the same data was presented moved this problem out of reach for most of the other networks we trained.

The alphabet matters. These models predict symbolic events in a closed world. English fluency, open-ended dialogue and useful general knowledge are different goals. [TinyStories](https://arxiv.org/abs/2305.07759) gives a relevant natural-language comparison. Its authors report coherent multi-paragraph stories from models below ten million parameters trained on a simplified synthetic corpus. No numeric threshold for general intelligence follows from either experiment.

Count embeddings when comparing language models. For example, the [configuration of the released TinyStories-1M checkpoint](https://huggingface.co/roneneldan/TinyStories-1M/blob/main/config.json) lists 50,257 vocabulary entries and a hidden size of 64. A dense table of that shape alone has 3,216,448 entries. In the six-event experiment the entire embedding table has six entries. This difference in what the alphabet has to express dominates the size comparison.

## 1. Learn what one partner means

The [physical agents](MOTION.md) evolved two opposite conventions. One signal can mean *choose this one* or *avoid this one*. The listener has two alternatives. We can ask exactly how much memory it takes to interpret the partner.

Start a 16-trial conversation with a randomly chosen convention. With probability ¾ the speaker sends a signal. The listener can choose the indicated object or the other one. Silence leaves two exchangeable objects. The listener only sees the result of the action it took. There is no label telling it which convention the partner uses.

With a stable speaker, the best possible rule can be stated in one sentence. **Keep the last conclusion from a trial with a signal.** A match that wins and an avoidance that loses both tell you to follow the next signal. The other two informative outcomes tell you to avoid it. Silence supplies no evidence. One bit suffices because the initial guess can also be one of the two possibilities.

With visibility `v` over `T` trials, expected optimal accuracy is

```text
½ + v/2 − [1 − (1 − v)^T] / (2T)
```

An informed prediction is perfect on a visible trial. Silence costs half a point in expectation. The first visible trial, if there is one, costs another half point. At ¾ visibility and 16 trials this gives **84.375%** to three decimal places.

[Exact enumeration](meaning/exact.json) scores all 262,144 possible rules in the specified stationary one-bit family. Six bits decide whether to press under each combination of state and observed relation. Twelve bits specify the new state after observing a result. The solver integrates over both possible encounter orders, outcomes and latent transitions. It also allows refusing both objects. The maximum with zero mutable bits is 50%. Exactly 64 one-bit tables reach the stable optimum. With 10% incorrect feedback and 5% probability of switching conventions between trials, 32 tables reach the one-bit maximum of 74.02%. A full posterior with the noise rates supplied reached 75.33% on a separate Monte Carlo test.

### A one-unit language model

We generate histories with uniformly random actions. A model learns next-token prediction from scratch and never sees an expert choice. To act, it compares the success versus failure logits under each candidate action. It then receives one result. The query operation is supplied. Runtime adaptation consists of updating the hidden state. This is related to [Algorithm Distillation](https://arxiv.org/abs/2210.14215), whose authors trained causal models on the action histories of learning algorithms. Here even the behavior that generated the training data was random.

An [initial sweep](meaning/outcomes.json) over ten GRU widths found three successes out of five at width four, with 157 parameters, on the stable task. Smaller widths stayed near chance. We then [specified a paired comparison](meaning/OBJECTIVE.md) using 20 fresh training seeds per width, 2,400 updates each, and a new evaluation bank of 4,096 conversations. The table counts training runs reaching 80% accuracy **before** state rounding.

| Hidden units | Five separate tokens | Predict outcome only | Six joint event tokens |
| ---: | ---: | ---: | ---: |
| 1 | 0/20 · 34 weights | 0/20 · 28 weights | **20/20 · 39 weights** |
| 2 | 0/20 · 69 | 20/20 · 60 | 20/20 · 78 |
| 3 | 1/20 · 110 | 20/20 · 98 | 20/20 · 123 |
| 4 | 4/20 · 157 | 20/20 · 142 | 20/20 · 174 |

The first stream alternates a relation (match, different or absent) with an outcome (win or loss). The second keeps the same stream but only trains the two relevant output logits. Counts for this condition exclude three unused output rows retained in the training files. The third groups a completed relation and outcome into one of six symbols. The model predicts the distribution over the **next** complete event. A future answer is never included in the prefix. The joint GRU has 27 gate coefficients and 12 readout coefficients, with one-hot input.

The primary paired comparison had 20 wins and no losses for joint vs stream at width one, exact two-sided sign test *p* = 0.00000191. The two arms also differ in unroll length, loss decomposition and number of output classes. This tests the whole representation change. The extra five coefficients alone have not been isolated.

[Threshold results](meaning/threshold.json) include a particularly strong check. After each recurrent step, quantize the scalar state to −1 or +1. Probe every state, relation and feedback pair, then compile the resulting behavior into the exact solver. **All 20 joint models implement optimal stable one-bit tables.** They produce four distinct tables. The empirical mean on the new histories is 84.23%, consistent with the exact result. Resetting state every round reduced it to 49.9%. Some wider models were damaged by one-bit rounding even when their full-precision policies worked.

### Back in unfamiliar mazes

[Physical transfer](meaning/small_transfer.json) uses 96 evolved speakers classified on independent worlds, 48 sequences of 16 fresh tasks per speaker and the same rooms under different decision rules. A positive and a negative starting convention receive equal weight in the reported average. A literal equality interface, a separately trained 20-parameter movement policy and a supplied choice between following and avoiding are outside the language model. Absent packets cause a first-encounter choice. A timeout without a press supplies no update.

| Listener | Same partner convention | Opposite convention from task 9 |
| --- | ---: | ---: |
| Always follow | 60.83% | 60.79% |
| Always avoid | 37.38% | 37.42% |
| Remember the last informative result | 83.55% | 77.29% |
| 39 weights, continuous hidden state | 83.59% | 77.18% |
| 39 weights, one-bit hidden state | **83.55%** | **76.79%** |

All 20 rounded models agreed on the first condition's aggregate score. One model did worse after a change. A table can be optimal for a stable partner yet behave differently on a history that would be impossible with that partner. The physical speaker's chance of silence also depends on its convention. The synthetic visibility assumption no longer holds. See the [larger models and controls](meaning/transfer.json).

### Six parameters do it too

The successful GRU has several gates and separate input and output parameters. How much of that machinery does the task need? In the [smaller experiment](meaning/TIED.md), each event has one learned number. A plain recurrent network uses the same number when reading an event and when predicting it. This is [weight tying](https://arxiv.org/abs/1608.05859) in one dimension.

For a state h and six learned numbers e, predict the next event with softmax over the six products h × e. When event j actually arrives, update the state to tanh(g × h + e[j]). The smallest working model fixes g = 1. There is no hidden bias and no special grouping of the weights for related events. The six numbers actually learned in seed 60, in order, are approximately

| | Follow and hit | Follow and miss | Avoid and hit | Avoid and miss | Silent hit | Silent miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input and output weight | −1.623 | +1.631 | +1.632 | −1.636 | +0.000 | +0.006 |

The symmetry is informative. Getting a hit after following and a miss after avoiding both count as evidence for following. The two silent results contribute almost nothing. The orientation of the sign is arbitrary.

The [new evaluation](meaning/tied.json) uses 20 new training seeds per scalar architecture and 4,096 fresh histories. Each training run saw 2,400 batches of 96 sequences with 16 events each. The first column measures next-event prediction on random histories, with lower values better. Stable and changed choice scores use the agent's own decisions and unrounded memory. The last column is the number of runs attaining the exact optimal decision rule after rounding to ±1.

| Predictor | Bits per event | Stable | Second half after reversal | Optimal with one bit |
| --- | ---: | ---: | ---: | ---: |
| Marginal event distribution | 2.561 | 50.0% | — | 0 |
| Only the last event, g = 0, six weights | 2.089 | 76.6% | 71.0% | 0/20 |
| **Fixed g = 1, six weights** | **1.947** | **84.6%** | **75.1%** | **20/20** |
| Learn g as well, seven weights | 1.941 | 84.6% | 61.4% | 0/20 |
| Also learn output biases, thirteen weights | 1.908 | 84.5% | 62.9% | 0/20 |
| Earlier 39-weight GRU, same fresh test | 1.908 | 84.6% | 74.8% | 20/20 |
| Process-aware optimum in the stable setting | 1.874 | 84.375% | — | attainable |

The analytic values are expectations. The sample can land slightly above or below them. The theoretical event loss uses the marginal entropy until the first signal. Thereafter the result of each action with a signal becomes predictable, saving one bit on the fraction of trials with a signal. Optimizing for choosing well and for modeling the whole distribution give different rankings. The six-weight model was optimal **for the decision**, while leaving predictive performance on the table.

The six-weight variant with five separate tokens and learned gain averaged 50.1% accuracy. Its prediction loss per token would have a different denominator. Erasing the six-event model's state before each decision gave 50.1% as well.

### Why seven weights can be worse than six

[Open the interactive example](meaning.html) at round 9. Seed 60 carries a state of −1 into a surprise miss. Its learned gain of 2.041 multiplies the old state. The miss adds +1.538. The result is still negative, so the rounded state goes straight back to −1. The same thing happens after any number of misses.

Press **Use ±0.5**. Now the old contribution is about −1.020. That same +1.538 miss changes the sign. This costs the same one bit of storage. The numerical scale is a supplied deployment choice.

For the observed embedding signs and positive gain, let r denote the positive magnitude of a stored bit. A sufficient interval for the **state transitions** is

    largest absolute silent weight < g × r < smallest absolute informative weight

The inequalities ensure that every informative event can replace the sign, while neither silent event can. The action readout must also associate the correct decision with each sign. The exact evaluator checks both. Across the 20 seven-weight models, the intersection of these intervals for r was approximately (0.0072, 0.740). We picked 0.5 after inspecting the weights. As a [follow-up test](meaning/SCALE.md), we rescored every model and ran the deployed interpreters with the same 96 evolved speakers on 48 fresh sixteen-trial histories each. We report equal weight for the two starting conventions.

| Scalar model | Rounded value | Optimal on synthetic task | Stable physical speaker | Opposite speaker from trial 9 |
| --- | --- | ---: | ---: | ---: |
| Fixed gain, six | ±1 | 20/20 | 83.86% | 77.62% |
| Learned gain, seven | ±1 | 0/20 | 51.19% | 51.18% |
| Learned gain, seven | ±0.5 | 20/20 | 83.86% | 77.62% |
| Gain and biases, thirteen | ±0.5 | 20/20 | 83.86% | 77.62% |

The [complete records](meaning/scale.json) include the learned numbers and each trial's score. Without rounding, the six-weight interpreter scored 84.82% and 78.57% respectively. The listener's 20-weight movement policy, picture equality and ability to choose between following and avoiding are still external to the predictor. These are escape rates for the listener. The [two-agent benchmark](FIELD.md) requires both escapes and has a different message format.

## 2. Learn four arbitrary words

Four words label four private switches through a permutation. We exclude four of the 24 dictionaries from training. In those four, each word maps to every switch equally often. This withholds whole assignments, with no new vocabulary. A learning history contains random words, random choices and binary replies. Evaluation replaces the random choice with the highest predicted chance of success.

### A decoder trained on every next token

The [decoder study](decoder/PLAN.md) uses two causal Transformer blocks, two heads, rotary positions and untied embeddings. Each of five training seeds saw the same event budget per variant. The three input formats use one symbol per word, choice and reply, a joint query and separate reply, or one symbol for a complete event. All three encodings are reversible. At deployment a prefix cache or a record of history is required in addition to the weights.

| Input | Weights | Familiar dictionaries | Withheld dictionaries | Last 8 on withheld | All four meanings after 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate, width 32 | 17,578 | 25.0% | 25.1% | 25.0% | 0.0% |
| Query, width 32 | 18,098 | 28.5% | 25.6% | 26.2% | 0.2% |
| Event, width 4 | 612 | 46.3% | 25.1% | 24.9% | 0.0% |
| Event, width 8 | 1,704 | 80.3% | 31.8% | 35.7% | 0.0% |
| Event, width 16 | 5,424 | 88.1% | 55.7% | 70.3% | 31.5% |
| Event, width 32 | 19,008 | 88.4% | 66.9% | 86.4% | 69.0% |

[All stationary results](decoder/stable.json) average 240 interactions of 24 turns per model. Each choice sees the model's own preceding actions and feedback. All-four recovery probes each possible next word without updating. Under [training with occasional dictionary redraws](decoder/drift.json), the largest event model scored 50.9% on a held-out stable dictionary and 37.8% in the second half after a switch. The latter improved from 18.3% with stationary training.

We also [continued 45 model runs](decoder/duration.json) to 16,000 updates and compared them on a fresh bank. The largest event decoder's familiar score was 88.30% at 3,200 updates and 88.41% at 16,000. Its withheld score **fell from 67.05% to 58.40%**. Wider event models learned information specific to the training set. Training explicitly excluded those four permutations, so assigning them low probability can be quite consistent with a good predictor of the training stream. Extending training or focusing the later loss on the observed outcome did not rescue the ordinary stream in this experiment.

### What changes if memory has addresses?

A [second comparison](lexicon/change.json) uses 960 histories of 32 choices per model, keeping the same withheld dictionaries. The mapping changes completely at turn 17 in a separate condition. The first two columns cover stable trials. The last two cover only the changed half and its final eight. Networks have five training seeds. Rows marked variable encountered occasional redraws during training. The 24-way posterior knows that the mapping is one-to-one and restarts on contradictions.

| Predictor | Weights | Stable mean | Stable last 8 | Changed mean | Changed last 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact permutation posterior | — | 90.7% | 100% | 78.3% | 98.9% |
| GRU, replies only | 14,722 | 24.9% | 25.1% | 25.1% | 24.8% |
| Four-head attention over past triples | 585 | 83.4% | 99.7% | 5.1% | 7.1% |
| Attention with learned recency, variable | 589 | 85.5% | 98.4% | 48.9% | 77.8% |
| Shared pair update | 17 | 90.6% | 100% | 65.3% | 95.8% |
| Update using prediction error, variable | 25 | 90.6% | 100% | 68.8% | 97.1% |

The 585-weight predictor can remember associations but is invariant to reordering its observations. It has no way to identify which conflicting evidence came last. The GRUs were difficult to optimize on these random logs. [The complete sweep](lexicon/online.json) includes full-stream prediction, smaller attention variants, a short memory window and resets at the true change point.

The 17-parameter network uses one initial score and eight pairs of learned write targets and rates. Each of 16 mutable cells is addressed by three facts about an observation. Did its word match, did its action match, and was the choice successful? Every update interpolates the old score toward a learned target. The 25-parameter version also lets each rate depend on the prediction error. These networks predict outcomes and **receive an explicit memory organization**. They are not conventional text decoders. Keeping the weights fixed is compatible with learning a great deal during an interaction.

## 3. Recombine two words

An eight-way task reveals a stronger distinction between remembering a command and combining its parts. A first word selects one of two banks and a second selects one of four buttons. Both private dictionaries vary. A correct press requires both components. There is a single binary reply, even when both components were wrong.

The [test design](phrases/PLAN.md) withholds eight of 48 complete dictionaries. For each new dictionary, the agent practices six of the eight possible commands. We then probe both remaining commands without feedback. Each component was used in practice. A blind guess gets 12.5%. If you know the six one-to-one assignments but have no further structure, only two alternatives remain. That stronger baseline is **50% per held-out query**.

| Model | Weights | Practiced commands | New combinations | Both new answers right |
| --- | ---: | ---: | ---: | ---: |
| Exact factorized posterior | — | 100% | 100% | 100% |
| Ordinary event Transformer | 25,248 | 42.4% | 25.0% | 3.9% |
| Flat 8×8 associations | 25 | 100% | 50.0% | 0.0% |
| Two tables, using the four-word weights directly | 25 | 94.0% | 93.8% | 91.9% |
| Two tables, trained on compound commands | 25 | 99.9% | **100%** | **100%** |
| Two tables, with the other component's confidence | 33 | 99.8% | 99.9% | 99.7% |

[Results](phrases/results.json) cover 480 histories of 48 practice attempts for each of five seeds. The best 25-weight model used the **same weights** for a 2×2 and a 4×4 matrix, 20 floating-point cells in total. The two factors receive the same reply. The flat predictor uses 64 cells. It chose the same remaining action for both unpracticed prompts. With arbitrary, noncompositional assignments the structured model fell to 18.0%, while the flat predictor still scored 50%. This is evidence for the usefulness and the limits of the supplied grammar.

### Can both parties learn at once?

In the [physical test](phrases/physical.json), two agents share the frozen 34-parameter motor controller and the 25-parameter update. Each has its own advance picture list grouped into banks. One explores until it discovers which switch works and escapes. It uses that private identity to choose two signals. The other uses the signals to choose a private identity, gets one press and must escape its own room. Each party sees one acknowledgement. There are **59 unique learned coefficients** shared between the roles, plus the picture lists, memory and other machinery. This setting supplies more structure than the [no-lesson experiment](FIELD.md).

After 48 practice interactions restricted to six meanings, the pair scored **98.79%** on the other two meanings. The flat pair scored 22.92% and independently shuffling the two signals on every interaction gave 13.12%. The structured pair averaged 75.58% during the first 48 attempts, including acquisition. After 192 practice attempts all 240 teams in each of five runs succeeded on both new meanings. The tests never update the agents.

A [separate test of 480 teams](phrases/wires.json) secretly permuted the two public alphabets once per team. If the translation preserved the two components, success after 48 trials stayed at 98.69%, exactly the same as the identity channel. A fixed random translation of whole phrases that destroyed the component structure gave 9.92%. This is the useful boundary of the result. The system acquired assignments within a provided grammar. It did not invent syntax.
