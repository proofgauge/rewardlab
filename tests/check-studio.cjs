// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { chromium, firefox, webkit } = require("playwright");

async function exportedFile(page, selector, expectedName) {
  const [file] = await Promise.all([
    page.waitForEvent("download"),
    page.locator(selector).click()
  ]);
  assert.equal(file.suggestedFilename(), expectedName);
  assert.equal(await file.failure(), null);
  return readFile(await file.path());
}

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = {chromium, firefox, webkit}[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unknown STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? {executablePath: process.env.CHROMIUM_PATH} : {});
  try {
    const page = await browser.newPage();
    const errors = [];
    const apiCalls = [];
    page.on("request", request => {
      const url = new URL(request.url());
      if (url.pathname.startsWith("/api/")) apiCalls.push(url.href);
    });
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, {waitUntil:"domcontentloaded"});
    await page.waitForLoadState("networkidle", {timeout:12000}).catch(() => {});
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea"))
          .filter(item => item.offsetWidth && item.offsetHeight);
        return {
          page: document.documentElement.scrollWidth,
          count: controls.length,
          outside: controls.filter(item => {
            const box = item.getBoundingClientRect();
            return box.left < -1 || box.right > window.innerWidth + 1;
          }).map(item => item.id || item.textContent.trim().slice(0, 40))
        };
      });
      assert.ok(layout.count > 0, "No controls rendered");
      assert.equal(layout.page, width, "Unexpected horizontal page scroll at " + width);
      assert.deepEqual(layout.outside, [], "Offscreen controls at " + width);
      await page.waitForFunction(() => document.getElementById("preview").naturalWidth > 0 &&
        document.getElementById("stats").textContent.includes("PRESET:"));
    }
    const download = page.locator("#dlJson");
    assert.equal(apiCalls.length, 1);
    const before = apiCalls[0];
    const result = page.waitForResponse("**/api/analyze?**");
    const range = page.locator('input[type="range"]:enabled').first();
    await range.evaluate(element => {
      element.value = "28";
      for (let index = 0; index < 5; index++) {
        element.stepUp();
        element.dispatchEvent(new Event("input", {bubbles:true}));
      }
      assertPending();
      function assertPending() {
        if (document.querySelector("#dlJson").hasAttribute("href") ||
            document.querySelector("#dlPng").hasAttribute("href") ||
            !document.querySelector("#preview").hidden) throw Error("Stale download");
      }
    });
    const bundle = await (await result).json();
    await page.waitForFunction(() => document.querySelector("#dlJson").hasAttribute("href") &&
      document.querySelector("#preview").naturalWidth > 0);
    assert.notEqual(apiCalls.at(-1), before);
    assert.equal(bundle.stats.episodes, 33);
    assert.match(await page.locator("#stats").textContent(), /EPISODES: 33 /);
    assert.equal(await page.locator("#preview").getAttribute("src"),
      await page.locator("#dlPng").getAttribute("href"));
    const name = bundle.stats.preset;
    const png = await exportedFile(page, "#dlPng", name + ".png");
    const json = await exportedFile(page, "#dlJson", name + "-analysis.json");
    assert.deepEqual(png, Buffer.from(bundle.png, "base64"));
    assert.deepEqual(json, Buffer.from(bundle.analysis));
    assert.ok(JSON.parse(json).history);
    assert.equal(apiCalls.length, 2, "Downloads should reuse the displayed run");
    await page.locator("#resetBtn").click();
    await page.waitForFunction(() => document.querySelector("#dlJson").hasAttribute("href"));
    assert.equal(apiCalls.at(-1), before);
    await page.route("**/api/analyze?**", route => route.abort(), {times:1});
    await range.press("ArrowRight");
    await page.getByText("Preview unavailable.", {exact:false}).waitFor();
    assert.equal(await download.getAttribute("href"), null);
    assert.equal(await page.locator("#dlPng").getAttribute("href"), null);
    await page.locator("#resetBtn").click();
    await page.waitForFunction(() => document.querySelector("#dlPng").hasAttribute("href"));
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log("Studio passed at eight widths with matching PNG and JSON downloads in " + engine);
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
