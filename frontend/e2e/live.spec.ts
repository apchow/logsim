import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

const committed = JSON.parse(
  readFileSync(join(__dirname, "../../examples/byod_template/example_report/pilot_report.json"), "utf-8"),
);

test("DEMO mode opens the bundled example report with no server", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("mode-badge")).toHaveText("DEMO");
  await page.getByRole("button", { name: "Open the example report" }).click();
  await expect(page.getByTestId("dashboard-title")).toContainText("Example network");
  await page.getByRole("button", { name: "Full report" }).click();
  await expect(page.getByTestId("hash-results_sha256")).toHaveText(committed.results_sha256);
});

test("LIVE mode refuses a plain-http server that isn't localhost", async ({ page }) => {
  await page.goto("/#/server");
  await page.getByLabel("Server address").fill("http://logsim.example.com");
  await page.getByRole("button", { name: "Connect" }).click();
  await expect(page.getByRole("alert")).toContainText("https://");
});

test("LIVE run of the example bundle, seeds 1-5, reproduces the committed report's hashes", async ({ page }, info) => {
  test.skip(info.project.name !== "chromium", "one full run is enough");
  await page.goto("/#/server");
  await page.getByLabel("Server address").fill("http://127.0.0.1:8765");
  await page.getByRole("button", { name: "Connect" }).click();
  await expect(page.getByTestId("mode-badge")).toHaveText("LIVE");

  await page.getByLabel("First seed").fill("1");
  await page.getByLabel("Number of seeds").fill("5");
  await page.getByLabel("Returns per year").fill(String(committed.impact.economics.annual_orders));
  await page.getByRole("button", { name: "Run the evaluation" }).click();

  await expect(page.getByTestId("eval-progress")).toBeVisible();
  await expect(page.getByTestId("dashboard-title")).toBeVisible({ timeout: 8 * 60_000 });
  for (const s of committed.impact.scenarios) {
    const rec = page.getByTestId(`recommendation-${s.scenario_id}`);
    if (s.cost_saving) await expect(rec).toContainText(s.recommended_policy);
  }
  await page.getByRole("button", { name: "Full report" }).click();
  await expect(page.getByTestId("hash-config_hash")).toHaveText(committed.config_hash);
  await expect(page.getByTestId("hash-results_sha256")).toHaveText(committed.results_sha256);
  await expect(page.getByTestId("hash-dataset_sha256")).toHaveText(committed.bundle.dataset_sha256);
});
