# Does the input representation change the apparent threshold?

Exploratory evidence prompted this comparison. On the stable process none of the 15 original GRUs of widths 1–3 exceeded chance by 1 point. Three of the five width-4 models reached the Bayesian score. The exact one-bit solution demonstrates a large gap between what a tiny controller could represent and what this training procedure found.

Run a fresh paired experiment on seeds 20–39. Each arm trains at widths 1, 2, 3 and 4. Use identical random-action logs, 2,400 AdamW updates and the same width-dependent learning rate. The first two arms also start with identical weights.

- Stream. Continue predicting the full sequence as the original five-token model did.
- Answer. Predict just the two outcome logits at the relevant positions, given the same interleaved sequence. Remove the three unused outputs in the deployed parameter count.
- Joint. Treat each completed relation/outcome pair as one of six possible tokens. Predict the next joint event, including the random action, with six-way cross entropy. At inference condition each outcome prediction on the candidate relation by comparing its two joint logits. A combined token is available only **after** acting and getting feedback. No hand-coded success-to-sign translation is available to the GRU.

Use the stable process as primary. Compare joint vs stream at width one as a paired intervention on tokenization, including the change in output shape, recurrent unroll length and loss. The criterion is at least 80% accuracy over a new common bank of 4,096 interactions. Report an exact two-sided sign test on discordant training runs and compare all other widths descriptively. Include resetting the state and one-bit rounding at every recurrent step. If a one-coordinate rounded model works, enumerate its resulting two-state machine to eliminate simulation error. Use 10% outcome corruption and a 5% convention change rate as a separate test of transfer from stationary training. Keep this shift separate from training on that data.
