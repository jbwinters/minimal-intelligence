// Local execution of the packed threshold networks. No training data or saved paths.
const FieldEngine = (() => {
  const K = 4;
  const clone = (matrix) => matrix.map((row) => [...row]);
  const matrix = () => Array.from({ length: K }, () => Array(K).fill(1));
  const bits = (x, n) => Array.from({ length: n }, (_, i) => (x >> i) & 1);
  const affine = (p, x) => x.reduce((sum, v, i) => sum + p[i + 1] * v, p[0]);
  const same = (memo, tile) =>
    memo < 0 ? 0 : 1 - bits(memo ^ tile, 16).reduce((a, b) => a + b, 0) / 8;

  function decode(hex) {
    const bytes = hex.match(/../g).map((x) => parseInt(x, 16));
    const b = bytes[0] & 7,
      width = bytes[0] >> 4,
      slim = (bytes[0] & 8) !== 0;
    const n = slim ? 14 + 2 * b + b * b : 22 + 7 * b + b * b;
    if (bytes.length !== Math.ceil((n * width) / 8) + 1) throw Error('Damaged model');
    const rawWeights = [];
    for (let i = 0; i < n; i++) {
      const ix = 1 + Math.floor((i * width) / 8);
      const raw =
        ((bytes[ix] | ((bytes[ix + 1] || 0) << 8)) >> ((i * width) % 8)) & ((1 << width) - 1);
      const signed = raw >= 1 << (width - 1) ? raw - (1 << width) : raw;
      rawWeights.push(i < (slim ? 2 + b : 4 + 5 * b) ? signed * 2 ** (5 - width) : signed);
    }
    // Embed the symmetric subnetwork in the common executor. Constant
    // connections are routing instructions, not additional parameters.
    const w = slim
      ? [
          rawWeights[0],
          0,
          rawWeights[1],
          0,
          ...Array(4 * b).fill(0),
          ...rawWeights.slice(2, -12),
          ...rawWeights.slice(-12, -8),
          ...Array(b).fill(0),
          rawWeights.at(-8),
          0,
          0,
          rawWeights.at(-7),
          1,
          0,
          0,
          0,
          ...rawWeights.slice(-6),
        ]
      : rawWeights;
    const start = 4 + 5 * b + b * (b + 1);
    return {
      b,
      n,
      bytes: bytes.length,
      w,
      read: w.slice(start, start + 4 + b),
      keep: w.slice(start + 4 + b, start + 8 + b),
      copy: w.slice(start + 8 + b, start + 12 + b),
      communication: w.slice(-6),
    };
  }

  // SplitMix64 matches the CPU rollout kernel, including its draw on forced steps.
  function stream(seed) {
    let s = BigInt(seed);
    const u = (x) => BigInt.asUintN(64, x);
    return () => {
      s = u(s + 0x9e3779b97f4a7c15n);
      let z = u((s ^ (s >> 30n)) * 0xbf58476d1ce4e5b9n);
      z = u((z ^ (z >> 27n)) * 0x94d049bb133111ebn);
      return Number((z ^ (z >> 31n)) >> 11n) / 9007199254740992;
    };
  }

  function generate(seed, change = true) {
    const next = stream(seed);
    const pick = (n) => Math.floor(n * next());
    const perm = (n = 4) => {
      const x = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) {
        const j = pick(i + 1);
        [x[i], x[j]] = [x[j], x[i]];
      }
      return x;
    };
    function pictures() {
      const out = [];
      while (out.length < K) {
        const p = pick(65536);
        if (bits(p, 16).reduce((x, y) => x + y, 0) % 2 && !out.includes(p)) out.push(p);
      }
      return out;
    }
    function maze(side) {
      const cells = new Set();
      const half = (side - 1) / 2;
      const nodes = [];
      for (let y = 0; y < half; y++)
        for (let x = 0; x < half; x++) nodes.push(1 + 2 * x + (1 + 2 * y) * side);
      const valid = new Set(nodes);
      const stack = [nodes[pick(nodes.length)]];
      cells.add(stack[0]);
      while (stack.length) {
        const p = stack.at(-1);
        const ports = [-2 * side, 2, 2 * side, -2]
          .map((d) => p + d)
          .filter((q) => valid.has(q) && !cells.has(q));
        if (!ports.length) {
          stack.pop();
          continue;
        }
        const q = ports[pick(ports.length)];
        cells.add(q);
        cells.add((p + q) / 2);
        stack.push(q);
      }
      for (const p of nodes)
        for (const q of [p + 2, p + 2 * side]) {
          if (valid.has(q) && next() < 0.23) cells.add((p + q) / 2);
        }
      const ground = [...cells].sort((a, b) => a - b);
      const [start, door, ...buttons] = perm(ground.length)
        .slice(0, 6)
        .map((i) => ground[i]);
      return { side, ground, start, door, buttons, heading: pick(4), seed: pick(2 ** 31) };
    }
    const left = pictures(),
      right = pictures(),
      early = perm();
    let late;
    do {
      late = perm();
    } while (early.some((x, i) => late[i] === x));
    return Array.from({ length: 64 }, (_, i) => {
      const order = change && i >= 32 ? late : early;
      const side = [7, 11, 15][(i + 2) % 3];
      return {
        a: { ...maze(side), pictures: left },
        b: { ...maze(side), pictures: order.map((j) => right[j]) },
        target: pick(4),
        wire: perm(),
      };
    });
  }

  function update(model, memo, pattern, feedback) {
    const x = [+(memo >= 0), same(memo, pattern), feedback];
    if (affine(model.keep, x) <= 0) return -1;
    return affine(model.copy, x) > 0 ? pattern : memo;
  }

  function move(model, own, nearby, draw) {
    const { b, w } = model;
    const current = bits(own, b);
    const weights = nearby.map((m, a) => {
      if (m < 0) return 0;
      let s = w[a];
      for (let j = 0; j < b; j++) s += w[4 + a * b + j] * current[j];
      for (let j = 0; j < b; j++) s += w[4 + 4 * b + j] * ((m >> j) & 1);
      return Math.exp(Math.min(60, Math.max(-60, s)));
    });
    let write = 0;
    for (let j = 0; j < b; j++)
      if (affine(w.slice(4 + 5 * b + j * (1 + b)), current) > 0) write |= 1 << j;
    const u = draw() * weights.reduce((x, y) => x + y);
    let sum = 0,
      turn = 0;
    for (let j = 0; j < 3; j++) {
      sum += weights[j];
      turn += Number(u >= sum);
    }
    return [turn, write];
  }

  function walk(model, room, target, book, wanted) {
    const receiver = book !== undefined;
    const draw = stream(room.seed);
    const openTiles = new Set(room.ground);
    const delta = [-room.side, 1, room.side, -1];
    const limit = 8 * room.side ** 2;
    const marks = new Uint8Array(room.side ** 2);
    const route = [],
      presses = [];
    let p = room.start,
      d = room.heading,
      opened = false,
      memo = -1;
    if (receiver && book[wanted] != null) memo = update(model, -1, book[wanted], 0);
    function record(pressed = false) {
      route.push({ p, d, opened, memo, pressed, write: null });
    }
    record();
    while (route.length <= limit && !(opened && p === room.door)) {
      const idx = room.buttons.indexOf(p);
      if (idx >= 0) {
        const view = room.pictures[idx];
        if (receiver && !presses.length && !book.includes(view) && book.length < K) {
          if (book.length === wanted) memo = update(model, -1, view, 0);
          book.push(view);
        }
        const inputs = [+(memo >= 0), same(memo, view), +opened, ...bits(marks[p], model.b)];
        if ((!receiver || book[wanted] != null) && affine(model.read, inputs) > 0) {
          if (opened || presses.length >= 2 * K) break;
          // Only the environment checks the goal at the attempted tile.
          opened = idx === target;
          presses.push({ t: route.length, view, p, ok: opened });
          memo = update(model, memo, view, opened ? 1 : -1);
          record(true);
          if ((!opened && receiver) || route.length > limit) break;
        }
      }
      const around = [0, 1, 2, 3].map((j) => p + delta[(d + j) & 3]);
      const sensory = around.map((q) => (openTiles.has(q) ? marks[q] : -1));
      const [turn, mark] = move(model, marks[p], sensory, draw);
      marks[p] = mark;
      route.at(-1).write = mark;
      p = around[turn];
      d = (d + turn) & 3;
      record();
    }
    return { route, presses, memo, opened, escaped: opened && p === room.door };
  }

  function revise(model, state, row, col, ack, mask) {
    const solo = state.reduce((sum, v) => sum + v[col], 0) === 1;
    const next = state.map((r, i) =>
      r.map((old, j) =>
        Number(
          affine(model.communication, [+(col === j), +(row === i), +ack, old, +(!mask && solo)]) >
            0,
        ),
      ),
    );
    return { next, reset: solo && !ack && !mask };
  }

  function run(model, cases, mode = 'normal') {
    const left = [],
      right = [];
    let send = matrix(),
      hear = matrix();
    return cases.map((trial, round) => {
      const before = { a: clone(send), b: clone(hear), left: [...left], right: [...right] };
      const a = walk(model, trial.a, trial.target);
      let b = null,
        x = -1,
        y = -1,
        word = -1,
        delivered = -1,
        valid = false,
        reset = false,
        otherReset = false;
      if (a.escaped && a.memo >= 0) {
        if (!left.includes(a.memo)) left.push(a.memo);
        x = left.indexOf(a.memo);
        word = Math.max(0, send[x].indexOf(1));
        delivered = mode === 'shuffle' ? trial.wire[word] : mode === 'silence' ? 0 : word;
        y = Math.max(0, hear[delivered].indexOf(1));
        b = walk(model, trial.b, trial.target, right, y);
        valid = b.presses.length > 0;
        if (valid && mode !== 'no_feedback') {
          const r = revise(model, send, x, word, b.opened, mode === 'mask_pool');
          const s = revise(model, hear, delivered, y, b.opened, mode === 'mask_pool');
          send = r.next;
          hear = s.next;
          reset = r.reset;
          otherReset = s.reset;
        }
      }
      return {
        a,
        b,
        trial,
        round,
        word,
        delivered,
        x,
        y,
        valid,
        reset,
        otherReset,
        before,
        success: !!b?.escaped,
        after: { a: clone(send), b: clone(hear), left: [...left], right: [...right] },
      };
    });
  }
  return { generate, run, decode };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = FieldEngine;
