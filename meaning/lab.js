// Tiny recurrent next-event language models. The private world selects
// feedback only after the network's decision, never as a network input.
const TokenLab = (() => {
  const eventNames = [
    'Follow · hit',
    'Follow · miss',
    'Avoid · hit',
    'Avoid · miss',
    'Quiet · hit',
    'Quiet · miss',
  ];
  const scenario = () => [0, 0, 2, 0, 0, 3, 0, 0, 1, 1, 3, 1, 1, 2, 1, 1];
  function predict(model, h) {
    const logits = model.embedding.map((e, j) => h * e + model.bias[j]);
    const scale = logits.map(Math.exp);
    const sum = scale.reduce((a, b) => a + b);
    const probability = scale.map((x) => x / sum);
    const follow = scale[0] / (scale[0] + scale[1]);
    const avoid = scale[2] / (scale[2] + scale[3]);
    const best = Number(logits[2] - logits[3] > logits[0] - logits[1]);
    return { logits, probability, follow, avoid, best };
  }
  function run(model, radius, history) {
    let state = radius ? -radius : 0;
    return history.map((condition) => {
      const h = state;
      const prior = predict(model, h);
      const action = condition >= 2 ? 2 : prior.best;
      const hit = condition >= 2 ? condition === 2 : condition === action;
      const event = action * 2 + Number(!hit);
      const carry = h * model.gain;
      const input = model.embedding[event];
      const raw = Math.tanh(carry + input);
      state = radius ? (raw > 0 ? radius : -radius) : raw;
      const next = predict(model, state);
      return { condition, h, prior, action, hit, event, carry, input, raw, state, next };
    });
  }
  return { eventNames, scenario, predict, run };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = TokenLab;
