// Optional browser smoke test. Uses a locally installed Playwright and Chromium.
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const path = require('node:path');

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const p = await browser.newPage({ viewport: { width: 1160, height: 940 } });
    const errors = [];
    p.on('pageerror', (e) => errors.push(e.message));
    await p.goto(pathToFileURL(path.join(__dirname, 'index.html')).href);
    assert.equal(await p.locator('#tabs button').count(), 8);
    if (process.env.CAPTURE)
      await p.screenshot({ path: path.join(process.env.CAPTURE, 'viewer.png') });
    await p.click('#jump');
    assert.match(await p.textContent('#event'), /no effect/);
    await p.click('#play');
    await p.waitForFunction(() => Number(document.querySelector('#progress').value) > 19);
    await p.click('#play');
    assert.ok(Number(await p.inputValue('#progress')) > 19);
    await p.click('#fog');
    for (let i of [0, 1, 2, 3, 4, 5, 6, 7]) {
      await p.selectOption('#scenario', { index: i });
      for (let j = 0; j < (i === 1 ? 5 : 8); j++) {
        await p.locator('#tabs button').nth(j).click();
        await p.locator('#progress').evaluate((e) => {
          e.value = e.max;
          e.dispatchEvent(new Event('input'));
        });
        const expected = await p.evaluate(([a, b]) => traces.cases[a].runs[b].escaped, [i, j]);
        assert.equal(await p.textContent('#status'), expected ? 'Escaped' : 'Failed');
      }
    }
    await p.setViewportSize({ width: 360, height: 780 });
    assert.ok(await p.evaluate(() => document.body.scrollWidth <= window.innerWidth));
    assert.deepEqual(errors, []);
    console.log('Replay controls, all 61 stage outcomes and mobile width verified');
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
