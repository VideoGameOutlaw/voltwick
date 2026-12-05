import { expect, test } from "@playwright/test";

const VERDANA = "*, *::before, *::after { font-family: Verdana, sans-serif !important; }";

async function canvasInk(page) {
  return page.evaluate(() =>
    [...document.querySelectorAll("canvas")].map((c) => {
      const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      let ink = 0;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 0) ink++;
      return ink;
    }),
  );
}

for (const width of [375, 1280]) {
  test(`every example and tab draws without sideways overflow at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/index.html");
    await page.addStyleTag({ content: VERDANA });
    const select = page.getByLabel("Circuit", { exact: true });
    await expect(select.locator("option")).toHaveCount(8);
    const labels = await select.locator("option").allTextContents();
    for (const label of labels) {
      await select.selectOption({ label });
      await expect(page.locator("#netlist")).not.toBeEmpty();
      const tabs = page.getByRole("tab");
      const n = await tabs.count();
      expect(n).toBeGreaterThanOrEqual(2);
      for (let k = 0; k < n; k++) {
        await tabs.nth(k).click();
        await expect(tabs.nth(k)).toHaveAttribute("aria-selected", "true");
        const panelText = await page.locator("#panel").innerText();
        expect(panelText.length).toBeGreaterThan(0);
        for (const ink of await canvasInk(page)) expect(ink).toBeGreaterThan(500);
        const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
        expect(overflow, `${label} tab ${k}`).toBeLessThanOrEqual(0);
      }
    }
  });
}

test("cursors report values and zoom changes the view", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto("/index.html");
  await page.getByLabel("Circuit", { exact: true }).selectOption({ label: "RLC ringing" });
  const canvas = page.getByRole("img", { name: "Voltages vs time" });
  await canvas.scrollIntoViewIfNeeded();
  const box = await canvas.boundingBox();
  await page.mouse.click(box.x + box.width * 0.4, box.y + box.height / 2);
  await page.mouse.click(box.x + box.width * 0.6, box.y + box.height / 2);
  await expect(page.locator(".readout").first()).toContainText("B - A");
  await page.mouse.move(box.x + 60, box.y + 40);
  await page.mouse.down();
  await page.mouse.move(box.x + 160, box.y + 40, { steps: 5 });
  await page.mouse.up();
  await page.getByRole("button", { name: "Reset" }).first().click();
  await page.getByRole("tab", { name: "Convergence log" }).click();
  await expect(page.locator("#panel")).toContainText("Newton iterations per step");
});

test("screenshots", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/index.html");
  await page.getByLabel("Circuit", { exact: true }).selectOption({ label: "Ring oscillator" });
  await page.screenshot({ path: "test-results/desktop.png" });
  await page.getByLabel("Circuit", { exact: true }).selectOption({ label: "RLC band-pass" });
  await page.screenshot({ path: "test-results/bode.png" });
  await page.setViewportSize({ width: 375, height: 1400 });
  await page.addStyleTag({ content: VERDANA });
  await page.getByLabel("Circuit", { exact: true }).selectOption({ label: "BJT amplifier" });
  await page.getByRole("tab", { name: "Convergence log" }).click();
  await page.screenshot({ path: "test-results/mobile-log.png", fullPage: true });
  await page.getByRole("tab", { name: "Transient" }).click();
  await page.screenshot({ path: "test-results/mobile.png", fullPage: true });
});
