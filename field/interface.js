const get = (id) => document.getElementById(id);
const say = (id, text) => {
  get(id).textContent = text;
};
const sounds = ['ka', 'mi', 'lo', 'tu'];
let model,
  rounds,
  index = 32,
  after = true,
  frame = 0,
  timer = 0,
  max = 0;

function pixels(x, color) {
  if (x == null) return '<span title="Undiscovered">?</span>';
  let dots = '';
  for (let i = 0; i < 16; i++)
    if ((x >> i) & 1) {
      dots += '<rect x="' + ((i % 4) + 1) + '" y="' + (1 + (i >> 2)) + '" width="1" height="1"/>';
    }
  return (
    '<svg width="24" height="24" viewBox="0 0 6 6" aria-label="Picture ' +
    x +
    '"><rect width="6" height="6" rx=".7" fill="' +
    color +
    '"/><g fill="#fff9db">' +
    dots +
    '</g></svg>'
  );
}

function draw(id, room, walk, time, tint) {
  const c = get(id),
    ctx = c.getContext('2d'),
    s = room.side,
    tile = c.width / s;
  const x = (p) => ((p % s) + 0.5) * tile,
    y = (p) => (Math.floor(p / s) + 0.5) * tile;
  function line(points, width, color) {
    ctx.beginPath();
    points.forEach(([a, b], j) => {
      if (j) ctx.lineTo(a, b);
      else ctx.moveTo(a, b);
    });
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  function circle(px, py, r, fill, border, w) {
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (border) {
      ctx.lineWidth = w;
      ctx.strokeStyle = border;
      ctx.stroke();
    }
  }
  const here = walk?.route[time];
  const marks = {};
  if (walk)
    for (let i = 0; i < time; i++) {
      const point = walk.route[i];
      if (point.write != null) marks[point.p] = point.write;
    }
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.fillStyle = '#193b34';
  ctx.fillRect(0, 0, c.width, c.height);
  for (let p = 0; p < s * s; p++) circle(x(p), y(p), 2, '#466256');
  for (const p of room.ground) {
    ctx.fillStyle = '#edeee2';
    ctx.fillRect(x(p) - tile / 2 - 0.5, y(p) - tile / 2 - 0.5, tile + 1, tile + 1);
    ctx.fillStyle = '#f8f7ed';
    ctx.beginPath();
    ctx.roundRect(x(p) - tile * 0.47, y(p) - tile * 0.47, tile * 0.94, tile * 0.94, tile * 0.07);
    ctx.fill();
    if (get('marks').checked && model.b && p in marks) {
      for (let i = 0; i < model.b; i++) {
        circle(
          x(p) + tile * (i * 0.16 - 0.08),
          y(p) - tile * 0.33,
          tile * 0.055,
          (marks[p] >> i) & 1 ? '#1b5848' : '#dce8e1',
          '#568374',
          1,
        );
      }
    }
  }
  const D = room.door,
    open = here?.opened;
  ctx.fillStyle = open ? '#94d7a5' : '#d9d9c8';
  ctx.fillRect(x(D) - 0.33 * tile, y(D) - 0.33 * tile, 0.66 * tile, 0.66 * tile);
  line(
    [
      [x(D) - tile * 0.17, y(D)],
      [x(D) + tile * 0.17, y(D)],
    ],
    tile * 0.055,
    '#1f4438',
  );
  line(
    [
      [x(D) + tile * 0.05, y(D) - tile * 0.13],
      [x(D) + tile * 0.18, y(D)],
      [x(D) + tile * 0.05, y(D) + tile * 0.13],
    ],
    tile * 0.055,
    '#1f4438',
  );
  circle(x(room.start), y(room.start), tile * 0.13, '#fcf7e2', tint, tile * 0.05);
  if (walk) {
    const trace = walk.route.slice(0, time + 1).map((e) => [x(e.p), y(e.p)]);
    line(trace, tile * 0.155, tint + '55');
    line(trace.slice(-7), tile * 0.1, tint + 'd5');
  }
  room.buttons.forEach((p, j) => {
    const g = room.pictures[j];
    if (get('target').checked && j === rounds[index].trial.target) {
      circle(x(p), y(p), tile * 0.427, null, '#bf8619', tile * 0.105);
      circle(x(p), y(p), tile * 0.427, null, '#ffe489', tile * 0.05);
    }
    const u = tile * 0.127;
    ctx.fillStyle = tint;
    ctx.beginPath();
    ctx.roundRect(x(p) - tile * 0.32, y(p) - tile * 0.32, tile * 0.64, tile * 0.64, tile * 0.068);
    ctx.fill();
    ctx.fillStyle = '#fffadf';
    for (let n = 0; n < 16; n++)
      if ((g >> n) & 1)
        ctx.fillRect(x(p) + ((n % 4) - 2) * u, y(p) + ((n >> 2) - 2) * u, u + 0.3, u + 0.3);
    const press = walk?.presses.filter((q) => q.p === p && q.t <= time).at(-1);
    if (press) {
      const a = x(p) + tile * 0.29,
        b = y(p) - tile * 0.29;
      circle(a, b, tile * 0.172, press.ok ? '#167649' : '#b7442b', '#fff', tile * 0.028);
      if (press.ok)
        line(
          [
            [a - 0.08 * tile, b],
            [a - 0.025 * tile, b + 0.062 * tile],
            [a + 0.08 * tile, b - 0.062 * tile],
          ],
          tile * 0.04,
          '#fff',
        );
      else
        for (const sign of [-1, 1])
          line(
            [
              [a - 0.055 * tile, b - sign * 0.055 * tile],
              [a + 0.055 * tile, b + sign * 0.055 * tile],
            ],
            tile * 0.04,
            '#fff',
          );
    }
  });
  if (here) {
    const shift = room.buttons.includes(here.p) || here.p === D;
    const u = shift ? tile * 0.73 : tile;
    ctx.save();
    ctx.translate(x(here.p) - (shift ? tile * 0.23 : 0), y(here.p) + (shift ? tile * 0.21 : 0));
    ctx.rotate((here.d * Math.PI) / 2);
    circle(0, 0, u * 0.29, '#ffd26c', '#16382f', u * 0.054);
    ctx.beginPath();
    ctx.moveTo(0, -u * 0.19);
    ctx.lineTo(u * 0.13, u * 0.115);
    ctx.lineTo(0, u * 0.055);
    ctx.lineTo(-u * 0.13, u * 0.115);
    ctx.closePath();
    ctx.fillStyle = '#19382e';
    ctx.fill();
    ctx.restore();
  }
}

function memory(id, state, head, side, cursor) {
  const left = side === 'a';
  const images = left ? head.left : head.right;
  let html =
    '<table aria-label="' +
    (left ? 'Scout picture to signal' : 'Listener signal to picture') +
    '"><thead><tr><th class="head">' +
    (left ? 'SEND' : 'READ') +
    '</th>';
  for (let i = 0; i < 4; i++)
    html += '<th scope="col">' + (left ? sounds[i] : pixels(images[i], '#445487')) + '</th>';
  html += '</tr></thead><tbody>';
  state.forEach((row, r) => {
    html += '<tr><th scope="row">' + (left ? pixels(images[r], '#187156') : sounds[r]) + '</th>';
    row.forEach((v, c) => {
      const focus = cursor[0] === r && cursor[1] === c;
      html +=
        '<td class="' +
        (v ? 'on' : '') +
        (focus ? ' focus' : '') +
        '" title="' +
        (v ? 'Available' : 'Excluded') +
        '">' +
        (v ? '●' : '–') +
        '</td>';
    });
    html += '</tr>';
  });
  get(id).innerHTML = html + '</tbody></table>';
}

function showState() {
  const r = rounds[index];
  get('after').setAttribute('aria-pressed', after);
  get('before').setAttribute('aria-pressed', !after);
  const book = after ? r.after : r.before;
  memory('sendTable', book.a, book, 'a', [r.x, r.word]);
  memory('hearTable', book.b, book, 'b', [r.delivered, r.y]);
  let status = 'No reservations changed.';
  if (!after) status = 'Starting memory for this round.';
  else if (r.reset || r.otherReset)
    status = r.reset && r.otherReset ? 'Both tables reopened.' : 'One table reopened.';
  else if (get('mode').value === 'no_feedback') status = 'Feedback withheld.';
  else if (
    JSON.stringify(r.before.a) !== JSON.stringify(book.a) ||
    JSON.stringify(r.before.b) !== JSON.stringify(book.b)
  )
    status = 'A new choice was reserved.';
  say('update', status);
}

function paint() {
  const r = rounds[index],
    cut = r.a.route.length - 1;
  const a = Math.min(cut, frame),
    b = Math.max(0, frame - cut);
  draw('left', r.trial.a, r.a, a, '#187156');
  draw('right', r.trial.b, r.b, b, '#445487');
  const view = frame >= cut;
  const sent = view && r.word >= 0;
  get('message').innerHTML = sounds
    .map(
      (s, i) =>
        '<span class="signal' + (sent && r.word === i ? ' said' : '') + '">' + s + '</span>',
    )
    .join('');
  say(
    'channel',
    !view
      ? 'Awaiting the scout'
      : !sent
        ? 'No message'
        : sounds[r.word] + '  →  ' + sounds[r.delivered] + '   /   slot ' + (r.y + 1),
  );
  const done = frame === max,
    bad = done && !r.success;
  get('result').className = !done ? 'neutral' : bad ? 'bad' : 'good';
  say(
    'result',
    !done ? (view ? 'Listener moving' : 'Scout moving') : r.success ? '✓ Both escaped' : '× Miss',
  );
  const noFeedback = get('mode').value === 'no_feedback';
  let title, explanation;
  if (!done) {
    title = view ? 'One attempt' : 'Searching';
    explanation = view
      ? 'The listener chooses a slot. It can discover new pictures as it walks.'
      : 'Only pressing a switch reveals whether it works.';
  } else if (!sent) {
    title = 'Nothing to send';
    explanation = r.a.escaped
      ? 'The scout reached the exit with an empty register.'
      : 'The scout failed to escape, so the listener got no signal.';
  } else if (!r.valid) {
    title = 'Time ran out';
    explanation = 'The listener never pressed a switch. Neither agent received feedback.';
  } else if (noFeedback) {
    title = 'No feedback';
    explanation = 'The agents see the pictures but their association tables never change.';
  } else if (r.reset || r.otherReset) {
    title = 'A signal stopped working';
    explanation =
      'An established choice failed. ' +
      (r.reset && r.otherReset
        ? 'Both agents release their reservations and can learn a new pairing.'
        : 'Only one agent releases its reservations.');
  } else if (r.b.opened && !r.b.escaped) {
    title = 'Right switch, no exit';
    explanation = 'The gate opened. The listener ran out of steps before it found the exit.';
  } else if (r.success) {
    const changed =
      JSON.stringify(r.before.a) !== JSON.stringify(r.after.a) ||
      JSON.stringify(r.before.b) !== JSON.stringify(r.after.b);
    title = changed ? 'A new association' : 'A familiar choice';
    explanation = changed
      ? 'Success reserves the chosen column for this row on each side.'
      : 'An established signal worked again. Both agents keep their current associations.';
  } else {
    const stuck =
      get('mode').value === 'mask_pool' && r.before.a.filter((row) => row[r.word]).length === 1;
    title = stuck ? 'Stuck on the old rule' : 'An unsuccessful try';
    explanation = stuck
      ? 'The hidden input prevents either agent from recognizing a failed commitment.'
      : 'A failed guess leaves the available choices unchanged. A later success can reserve a column.';
  }
  say('title', title);
  say('explain', explanation);
  function count(w, j) {
    if (!w) return 'No attempt';
    const n = w.presses.filter((p) => p.t <= j).length;
    return n + (n === 1 ? ' press' : ' presses');
  }
  say('scoutInfo', count(r.a, a));
  say('listenerInfo', r.b ? count(r.b, b) : 'No signal');
  say('leftNote', a + ' actions · ' + (r.a.route[a].opened ? 'gate open' : 'gate closed'));
  say(
    'rightNote',
    r.b
      ? b + ' actions · ' + (r.b.route[b].opened ? 'gate open' : 'gate closed')
      : 'Waiting for a signal',
  );
  get('seek').value = frame;
  say('action', frame + ' / ' + max);
}

function pause() {
  cancelAnimationFrame(timer);
  timer = 0;
  say('play', frame === max ? '▶ Replay' : '▶ Play');
}

function select(i) {
  index = Math.min(63, Math.max(0, i));
  const r = rounds[index];
  max = r.a.route.length - 1 + (r.b ? r.b.route.length - 1 : 0);
  frame = max;
  pause();
  get('seek').max = max;
  say('round', 'Round ' + String(index + 1).padStart(2, '0'));
  get('prev').disabled = index === 0;
  get('next').disabled = index === 63;
  document
    .querySelectorAll('.ticks button')
    .forEach((button, j) => button.setAttribute('aria-pressed', j === index));
  after = true;
  showState();
  paint();
}

function rebuild() {
  const seed = Math.min(999999, Math.max(0, Math.trunc(+get('seed').value) || 0));
  get('seed').value = seed;
  const changed = get('change').value === 'yes';
  const hex = weights[get('model').value];
  model = FieldEngine.decode(hex);
  rounds = FieldEngine.run(model, FieldEngine.generate(seed, changed), get('mode').value);
  say('bytes', model.bytes + ' bytes · ' + model.n + ' weights');
  say('payload', hex);
  say(
    'storage',
    'The file uses ' +
      model.bytes +
      ' bytes for the packed weights and header. Each agent also needs a four-picture catalogue, 16 association bits, one image register, a heading, random state and ' +
      model.b +
      ' writable bits per open tile. The simulation code and temporary calculations are separate.',
  );
  get('marks').disabled = !model.b;
  if (!model.b) get('marks').checked = false;
  say('secondLabel', changed ? '33–64   New pairing' : '33–64   Same pairing');
  for (const [i, name] of ['first', 'second'].entries()) {
    const ticks = get(name);
    ticks.replaceChildren();
    const group = rounds.slice(i * 32, i * 32 + 32);
    say(i ? 'scoreB' : 'scoreA', group.filter((r) => r.success).length + ' / 32');
    for (const r of group) {
      const button = document.createElement('button');
      button.title = 'Round ' + (r.round + 1) + ' · ' + (r.success ? 'Both escaped' : 'Miss');
      button.setAttribute('aria-label', button.title);
      button.className = r.success ? 'hit' : 'miss';
      button.addEventListener('click', () => select(r.round));
      ticks.append(button);
    }
  }
  select(index);
}

get('before').onclick = () => {
  after = false;
  showState();
};
get('after').onclick = () => {
  after = true;
  showState();
};
get('prev').onclick = () => select(index - 1);
get('next').onclick = () => select(index + 1);
document
  .querySelectorAll('[data-jump]')
  .forEach((b) => (b.onclick = () => select(+b.dataset.jump)));
for (const id of ['target', 'marks']) get(id).onchange = paint;
for (const id of ['model', 'mode', 'change', 'seed']) get(id).onchange = rebuild;
get('new').onclick = () => {
  get('seed').value = (+get('seed').value + 1) % 1000000;
  rebuild();
};
get('reset').onclick = () => {
  for (const id of ['model', 'mode', 'change']) get(id).selectedIndex = 0;
  get('seed').value = 2;
  index = 32;
  get('marks').checked = false;
  get('target').checked = true;
  rebuild();
};
get('seek').oninput = () => {
  frame = +get('seek').value;
  pause();
  paint();
};
get('play').onclick = () => {
  if (timer) {
    pause();
    return;
  }
  if (frame >= max) frame = 0;
  const start = performance.now(),
    offset = frame,
    duration = Math.max(13, Math.min(150, 6600 / max));
  function tick(now) {
    frame = Math.min(max, offset + Math.floor(Math.max(0, now - start) / duration));
    if (frame === max) {
      pause();
      after = true;
      showState();
    } else timer = requestAnimationFrame(tick);
    paint();
  }
  say('play', 'Ⅱ Pause');
  after = false;
  showState();
  timer = requestAnimationFrame(tick);
};
rebuild();
