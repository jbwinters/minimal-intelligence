# A standard causal language model

The previous experiments used either a recurrent network or explicit lookup machinery. Here there is one regular decoder, trained to predict *every* next token of random four-word histories. There are no fixed comparisons between words or actions inside the model. Its only storage is its prefix. Use two pre-normalization Transformer blocks, two attention heads with rotary positions, width d, GELU hidden width 2d, untied input and output embeddings and one learned start symbol in the input vocabulary only. Try d = 4, 8, 16, 32. Compare the same initial training logs across three reversible ways of encoding them.

| Input format | Vocabulary | Tokens per trial | Action selection |
| --- | ---: | ---: | --- |
| Stream | 10 | 3 | Append a word and tentative action and compare the two outcome logits. |
| Query | 18 | 2 | Append the joint word–action token and compare the two outcome logits. |
| Event | 32 | 1 | Compare success vs failure logits for the same word and action in the predicted joint distribution. |

Only the chosen action and the single observed outcome enter history. Each supply of candidate logits is a forecast. Training uses 20 permutations and evaluation withholds four whole dictionaries. Primary comparison is average reward over the first 24 interactions with each new stable withheld dictionary, equally weighted. Match all training lengths and numbers of events across token formats. Inspect complete recovery, accuracy on the last eight trials, known permutations, labels shuffled across history and an unannounced change at halfway. Record all seeds. Include a changing training process as a separate extension if resources permit. This protocol tests a narrow sequence prediction problem with a supplied decision rule. It does not test text generation or natural language.
