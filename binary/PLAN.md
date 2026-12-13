# Can one bit per potential association suffice?

Uniform rounding to one bit put the learned 25-parameter writer near chance when both sides had to adapt. This does not establish an information limit. Use the same four-by-four memory address convention and simultaneous updates but let each cell contain just 0 or 1. Start with either an all-zero or all-one array. Choose the first set bit in the current row, defaulting to its first entry on an empty row. After the outcome update each cell using the same function of four bits.

- Was this column selected?
- Was this row queried?
- Was the press successful?
- Was the cell set before this update?

There are 65,536 such functions and two initializations. Both agents use the same function. Evaluate **all** of them on 576 fixed training histories of 32 rounds with independent random queries and balanced relative orderings. Maximize total successful interactions. Resolve ties by smaller numerical code. Search three nested model classes. First test a single threshold gate on four bits and a bias. Then allow separate threshold gates for success and failure. Finally remove the linearity constraint. For threshold models, search integer coefficients in −5 to 5 inclusive. A full table need not be a single linear threshold neuron.

Check held-out rewards, how often a complete code develops, re-pairing and generalization to other alphabet sizes. Use 4,608 new histories, including unannounced changes, and a separate physical bank with 480 teams. Compare to the previous floating point predictors. Preserve a fixed arbitrary sender as a control. These are restrictions on a particular family of local simultaneous updates, not a bound on all possible communicators. For example, the first response on which a speaker and listener disagree supplies useful data but does not reveal either private indexing.
