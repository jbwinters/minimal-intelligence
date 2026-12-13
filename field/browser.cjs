// Runs with a local Playwright browser, no remote dependencies or web server.
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const p = await browser.newPage({ viewport: { width: 1290, height: 1000 } });
    const problems = [];
    p.on('pageerror', (e) => problems.push(e.message));
    p.on('request', (r) => {
      if (!r.url().startsWith('file:')) problems.push(r.url());
    });
    await p.goto(pathToFileURL(path.join(__dirname, '..', 'field.html')).href);
    assert.deepEqual(problems, []);
    assert.equal(await p.locator('.ticks button').count(), 64);
    assert.equal(await p.textContent('#round'), 'Round 33');
    assert.match(await p.textContent('#update'), /Both tables reopened/);
    if (process.env.CAPTURE)
      await p.screenshot({ path: path.join(process.env.CAPTURE, 'lab.png'), fullPage: true });
    await p.click('#before');
    assert.equal(await p.locator('#sendTable .on').count(), 4);
    await p.click('#after');
    assert.equal(await p.locator('#sendTable .on').count(), 16);
    await p.click('#prev');
    assert.equal(await p.textContent('#round'), 'Round 32');
    await p.click('#next');
    await p.selectOption('#mode', 'mask_pool');
    assert.match(await p.textContent('#scoreB'), /^0 /);
    await p.selectOption('#change', 'no');
    assert.match(await p.textContent('#scoreB'), /^32 /);
    await p.selectOption('#model', '22');
    assert.ok(await p.isDisabled('#marks'));
    assert.match(await p.textContent('#bytes'), /12 bytes/);
    await p.selectOption('#model', 's17');
    assert.match(await p.textContent('#bytes'), /10 bytes · 17 weights/);
    assert.ok(await p.isEnabled('#marks'));
    await p.selectOption('#model', 's14');
    assert.match(await p.textContent('#bytes'), /8 bytes · 14 weights/);
    await p.click('#new');
    assert.equal(await p.inputValue('#seed'), '3');
    await p.selectOption('#mode', 'shuffle');
    await p.selectOption('#model', '30');
    await p.check('#marks');
    await p.uncheck('#target');
    await p.click('[data-jump="63"]');
    assert.equal(await p.textContent('#round'), 'Round 64');
    await p.click('#play');
    await p.waitForFunction(
      () =>
        document.getElementById('play').textContent.includes('Pause') &&
        Number(document.getElementById('seek').value) < Number(document.getElementById('seek').max),
    );
    await p.click('#play');
    await p.click('#reset');
    await p.click('#first button:nth-child(4)');
    assert.equal(await p.textContent('#round'), 'Round 04');
    for (const width of [1024, 800, 740, 680, 490, 375, 320]) {
      await p.setViewportSize({ width, height: 820 });
      const overflow = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(overflow <= 0, 'horizontal overflow at ' + width + ' by ' + overflow);
      if (width === 375 && process.env.CAPTURE)
        await p.screenshot({ path: path.join(process.env.CAPTURE, 'narrow.png'), fullPage: true });
    }
    assert.deepEqual(problems, []);
    console.log('Offline page and controls passed at desktop size and seven narrower widths');
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
