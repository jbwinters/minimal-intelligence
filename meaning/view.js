(() => {
  const el = (id) => document.getElementById(id);
  const show = (id, s) => {
    el(id).textContent = s;
  };
  const pct = (x) => (100 * x).toFixed(1) + '%';
  const f = (x) => (x < 0 ? '−' : x > 0 ? '+' : '') + Math.abs(x).toFixed(3);
  const names = ['follow', 'avoid', 'choose the first switch'];
  let history = TokenLab.scenario(),
    at = 8;
  for (let s = 60; s < 80; s++) el('seed').add(new Option(String(s)));
  for (let i = 0; i < 16; i++) {
    const button = document.createElement('button');
    button.dataset.index = i;
    button.onclick = () => {
      at = i;
      draw();
    };
    el(i < 8 ? 'left' : 'right').append(button);
  }
  function draw() {
    const net = models[el('model').value + el('seed').value];
    const radius = Number(el('memory').value);
    const rows = TokenLab.run(net, radius, history);
    show('score', rows.filter((x) => x.hit).length + ' / 16 hits');
    document.querySelectorAll('[data-index]').forEach((button, j) => {
      const x = rows[j];
      const text = 'Round ' + (j + 1) + ', ' + TokenLab.eventNames[x.event];
      button.title = text;
      button.setAttribute('aria-label', text);
      button.setAttribute('aria-pressed', j === at ? 'true' : 'false');
      button.className = x.action === 2 ? 'quiet' : x.hit ? 'hit' : 'miss';
      button.innerHTML = String(j + 1).padStart(2, '0') + '<b>' + (x.hit ? '✓' : '×') + '</b>';
    });
    el('world').selectedIndex = history[at];
    el('prev').disabled = !at;
    el('nextRound').disabled = at === 15;
    show('step', 'Round ' + String(at + 1).padStart(2, '0'));
    const x = rows[at];
    const signal = x.action !== 2;
    show('pf', signal ? pct(x.prior.follow) : '—');
    show('pv', signal ? pct(x.prior.avoid) : '—');
    el('pa').classList.toggle('picked', x.action === 0);
    el('pb').classList.toggle('picked', x.action === 1);
    show(
      'choice',
      signal
        ? 'The listener decides to ' + names[x.action] + ' the signal.'
        : 'Without a signal the listener takes the first switch.',
    );
    el('events').innerHTML = x.prior.probability
      .map(
        (p, j) =>
          '<tr class="' +
          (j === x.event ? 'active' : '') +
          '"><td>' +
          TokenLab.eventNames[j] +
          '</td><td><div class="bar"><i><em style="width:' +
          pct(p) +
          '"></em></i>' +
          pct(p) +
          '</div></td><td>' +
          f(net.embedding[j]) +
          '</td></tr>',
      )
      .join('');
    show('before', f(x.h));
    show('gain', net.gain.toFixed(3));
    for (const k of ['carry', 'input', 'raw']) show(k, f(x[k]));
    show('new', f(x.state));
    show(
      'story',
      signal
        ? (x.hit ? 'The switch worked. ' : 'The switch failed. ') +
            'The result favors ' +
            (x.condition === 0 ? 'following' : 'avoiding') +
            ' the signal.'
        : 'The switch ' +
            (x.hit ? 'worked' : 'failed') +
            ', but a quiet round gives no evidence about what the stranger means.',
    );
    show('next', 'Next signal → ' + names[x.next.best]);
    const max = Math.max(...net.embedding.map(Math.abs));
    if (radius && max < net.gain * radius) {
      show(
        'why',
        'Memory is stuck. Even the strongest event (' +
          max.toFixed(3) +
          ') is smaller than the carried evidence (' +
          Math.abs(x.carry).toFixed(3) +
          '). No token can change the sign.',
      );
    } else if (!radius) {
      show(
        'why',
        'The full numerical value carries into the next round. A strong prior belief can take several misses to reverse.',
      );
    } else if (!signal) {
      show(
        'why',
        'The small weight on this quiet event preserves the prior sign. The listener keeps its interpretation.',
      );
    } else if (x.next.best !== x.prior.best) {
      show(
        'why',
        'The new evidence outweighs the old. The stored sign changes and the next signal will get the opposite response.',
      );
    } else {
      show(
        'why',
        'The result leaves the sign unchanged. One bit is enough to keep this interpretation until a contradiction arrives.',
      );
    }
  }
  for (const id of ['model', 'memory', 'seed']) el(id).onchange = draw;
  el('world').onchange = () => {
    history[at] = el('world').selectedIndex;
    draw();
  };
  el('prev').onclick = () => {
    at--;
    draw();
  };
  el('nextRound').onclick = () => {
    at++;
    draw();
  };
  el('half').onclick = () => {
    el('memory').value = '0.5';
    draw();
  };
  el('full').onclick = () => {
    el('memory').value = '1';
    draw();
  };
  el('reset').onclick = () => {
    el('memory').value = '1';
    el('model').value = 'learned';
    el('seed').value = '60';
    history = TokenLab.scenario();
    at = 8;
    draw();
  };
  draw();
})();
