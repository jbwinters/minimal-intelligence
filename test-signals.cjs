// Optional browser test. Compare every interactive state with Python.
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
const expected = JSON.parse(
  execFileSync(
    process.env.PYTHON || 'python3',
    [
      '-B',
      '-c',
      `
import json
import torch
from channel import Wire, load
from signals_export import WORLDS, example
from context_test import transmit, receive
torch.set_num_threads(1)
agents = [Wire(load(i)) for i in range(3)]
rows = []
for seed in WORLDS:
    for noise in (0.,.05):
        case = example(seed, noise)
        a, b = [[(x['bits'],i) for i,x in enumerate(case[k])] for k in ('a','b')]
        for idx, sender in enumerate(agents):
            for j in (0,1):
                listener = agents[(idx+j)%3]
                for strategy in ('1','2','3','4','short','rank'):
                    for tag in range(8):
                        packet = transmit(sender,a,tag,strategy)
                        rows.append([packet,receive(listener,b,packet,strategy)])
print(json.dumps(rows))
`,
    ],
    { cwd: __dirname, encoding: 'utf8' },
  ),
);
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const p = await browser.newPage({ viewport: { width: 1160, height: 940 } });
    const errors = [];
    p.on('pageerror', (e) => errors.push(e.message));
    await p.goto(pathToFileURL(path.join(__dirname, 'signals.html')).href);
    assert.match(await p.textContent('#result'), /Miss/);
    await p.getByRole('button', { name: '2', exact: true }).click();
    assert.match(await p.textContent('#result'), /Correct/);
    await p.click('#fail');
    assert.match(await p.textContent('#result'), /Miss/);
    if (process.env.CAPTURE)
      await p.screenshot({ path: path.join(process.env.CAPTURE, 'signals.png') });
    await p.getByRole('button', { name: 'Rank' }).click();
    assert.match(await p.textContent('#result'), /Correct/);
    const results = await p.evaluate(() => {
      const seen = [];
      for (let w = 0; w < world.options.length; w++)
        for (let n = 0; n < 2; n++)
          for (let i = 0; i < 3; i++)
            for (let r = 0; r < 2; r++)
              for (let k = 1; k <= 6; k++)
                for (let t = 0; t < 8; t++) {
                  world.selectedIndex = w;
                  noise.selectedIndex = n;
                  pair.selectedIndex = i;
                  partner.selectedIndex = r;
                  length = k;
                  selected = t;
                  render();
                  seen.push([
                    Array.from(el('tokens').children, (x) => Number(x.textContent)),
                    Array.from(el('listener').children).findIndex((x) =>
                      x.classList.contains('active'),
                    ),
                  ]);
                }
      return seen;
    });
    assert.equal(results.length, expected.length);
    results.forEach((x, i) => assert.deepEqual(x, expected[i], 'state ' + i));
    await p.setViewportSize({ width: 360, height: 760 });
    assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log(
      'Matched',
      expected.length,
      'messages and decisions, no browser errors or mobile overflow',
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
