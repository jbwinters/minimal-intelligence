const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const p = await browser.newPage({ viewport: { width: 1190, height: 1150 } });
    const errors = [];
    p.on('pageerror', (e) => errors.push(e.message));
    p.on('request', (r) => {
      if (!r.url().startsWith('file:')) errors.push(r.url());
    });
    await p.goto(pathToFileURL(path.join(__dirname, '..', 'study.html')).href);
    assert.deepEqual(errors, []);
    assert.deepEqual(await p.locator('.value').allTextContents(), ['88.64%', '94.92%', '97.64%']);
    assert.equal(await p.locator('svg path').count(), 3);
    assert.match(await p.textContent('#answer'), /17 weights/);
    if (process.env.CAPTURE)
      await p.screenshot({ path: path.join(process.env.CAPTURE, 'summary.png'), fullPage: true });
    await p.selectOption('#target', '95%');
    assert.match(await p.textContent('#answer'), /22 weights/);
    await p.selectOption('#period', '0');
    assert.match(await p.textContent('#answer'), /No tested/);
    assert.deepEqual(await p.locator('.value').allTextContents(), ['69.97%', '75.86%', '78.18%']);
    await p.selectOption('#period', '1');
    await p.selectOption('#target', '75%');
    assert.match(await p.textContent('#answer'), /22 weights/);
    await p.locator('#round').focus();
    await p.keyboard.press('End');
    assert.equal(await p.textContent('#marker'), 'Round 64 / 64');
    await p.locator('#plot').click({ position: { x: 40, y: 99 } });
    assert.equal(await p.textContent('#marker'), 'Round 1 / 64');
    await p.reload();
    for (const width of [1024, 800, 740, 680, 490, 375, 320]) {
      await p.setViewportSize({ width, height: 830 });
      const overflow = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(overflow <= 0, 'horizontal overflow at ' + width + ' by ' + overflow);
      if (width === 375 && process.env.CAPTURE)
        await p.screenshot({
          path: path.join(process.env.CAPTURE, 'summary-narrow.png'),
          fullPage: true,
        });
    }
    await p.locator('header a[href="field.html"]').click();
    assert.match(await p.title(), /Two strangers/);
    await p.goBack();
    await p.locator('header a[href="meaning.html"]').click();
    assert.match(await p.title(), /one bit/);
    assert.deepEqual(errors, []);
    console.log('Study explorer controls, linked demos, desktop and seven narrower widths passed');
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
