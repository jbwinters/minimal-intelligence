const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const p = await browser.newPage({ viewport: { width: 1190, height: 1060 } });
    const problems = [];
    p.on('pageerror', (e) => problems.push(e.message));
    p.on('request', (r) => {
      if (!r.url().startsWith('file:')) problems.push(r.url());
    });
    await p.goto(pathToFileURL(path.join(__dirname, '..', 'meaning.html')).href);
    assert.deepEqual(problems, []);
    assert.equal(await p.locator('.block button').count(), 16);
    assert.equal(await p.locator('tr.active').count(), 1);
    assert.equal(await p.textContent('#step'), 'Round 09');
    assert.match(await p.textContent('#why'), /stuck/);
    assert.match(await p.textContent('#next'), /follow/);
    assert.equal(await p.textContent('#score'), '8 / 16 hits');
    if (process.env.CAPTURE)
      await p.screenshot({ path: path.join(process.env.CAPTURE, 'tokens.png'), fullPage: true });
    await p.click('#half');
    assert.match(await p.textContent('#next'), /avoid/);
    assert.equal(await p.textContent('#score'), '13 / 16 hits');
    await p.click('#prev');
    assert.match(await p.textContent('#next'), /follow/);
    await p.click('#nextRound');
    await p.selectOption('#world', { index: 0 });
    assert.match(await p.textContent('#next'), /follow/);
    await p.selectOption('#world', { index: 3 });
    assert.equal(await p.textContent('#pf'), '—');
    await p.selectOption('#memory', '0');
    assert.match(await p.textContent('#why'), /full numerical/);
    await p.click('#reset');
    await p.selectOption('#model', 'unit');
    assert.match(await p.textContent('#next'), /avoid/);
    await p.selectOption('#seed', '79');
    await p.selectOption('#model', 'bias');
    await p.click('[data-index="15"]');
    assert.equal(await p.isDisabled('#nextRound'), true);
    await p.click('[data-index="0"]');
    assert.equal(await p.isDisabled('#prev'), true);
    await p.click('#reset');
    for (const width of [1024, 800, 740, 680, 490, 375, 320]) {
      await p.setViewportSize({ width, height: 830 });
      const overflow = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(overflow <= 0, 'horizontal overflow at ' + width + ' by ' + overflow);
      if (width === 375 && process.env.CAPTURE)
        await p.screenshot({
          path: path.join(process.env.CAPTURE, 'tokens-narrow.png'),
          fullPage: true,
        });
    }
    assert.deepEqual(problems, []);
    console.log('Language lab controls passed at desktop size and seven narrower widths');
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
