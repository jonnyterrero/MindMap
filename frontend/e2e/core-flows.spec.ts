import { test, expect } from "@playwright/test";
import { getE2ECredentials } from "./helpers/credentials";
import { completeDailyCheckIn } from "./helpers/checkin";
import { uniqueLabel } from "./helpers/unique";

/**
 * M1.4 — authenticated beta journey:
 * check-in → journal → insights/baseline → medications.
 *
 * Project wiring (playwright.config.ts) only loads this file when
 * E2E_TEST_EMAIL / E2E_TEST_PASSWORD are set. The beforeEach skip is a
 * second guard so listing/running without credentials stays green.
 */
test.describe("M1.4 core authenticated flows", () => {
  test.beforeEach(() => {
    test.skip(
      !getE2ECredentials().configured,
      "Set E2E_TEST_EMAIL and E2E_TEST_PASSWORD to run authenticated E2E"
    );
  });

  test("daily check-in completes and updates home state", async ({ page }) => {
    await completeDailyCheckIn(page);

    await page.goto("/home");
    await expect(page).toHaveURL(/\/home$/);
    await expect(page.getByTestId("home-checkin-done")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("link", { name: /Update check-in/i })).toBeVisible();
  });

  test("journal entry can be created, viewed, and cleaned up", async ({ page }) => {
    const title = uniqueLabel("e2e-journal");
    const body = `E2E journal body for ${title}`;

    await page.goto("/journal");
    await expect(page.getByRole("heading", { name: "Journal", level: 1 })).toBeVisible();

    await page.getByTestId("journal-new-entry").click();
    await expect(page.getByTestId("journal-new-form")).toBeVisible();

    await page.getByTestId("journal-title").fill(title);
    await page.getByTestId("journal-content").fill(body);
    await page.getByTestId("journal-save").click();

    const entry = page.locator('[data-testid="journal-entry"]').filter({
      hasText: title,
    });
    await expect(entry).toBeVisible({ timeout: 15_000 });
    await expect(entry.getByText(body)).toBeVisible();

    // Reload so the optimistic temp id is replaced by the persisted row.
    await page.reload();
    const persisted = page.locator('[data-testid="journal-entry"]').filter({
      hasText: title,
    });
    await expect(persisted).toBeVisible({ timeout: 30_000 });
    await persisted.getByRole("button", { name: "Delete entry" }).click();
    await expect(persisted).toHaveCount(0, { timeout: 15_000 });
  });

  test("insights and 10-day baseline views render with disclaimer", async ({ page }) => {
    await page.goto("/insights");
    await expect(page).toHaveURL(/\/insights$/);
    await expect(page.getByRole("heading", { name: "Insights", level: 1 })).toBeVisible();
    await expect(page.getByTestId("insights-view")).toBeVisible();
    await expect(page.getByRole("note", { name: "Medical disclaimer" }).first()).toBeVisible();
    await expect(page.getByText(/not medical|self-tracking/i).first()).toBeVisible();

    await page.goto("/baseline");
    await expect(page).toHaveURL(/\/baseline$/);

    const locked = page.getByTestId("baseline-locked");
    const report = page.getByTestId("baseline-report");
    await expect(locked.or(report)).toBeVisible({ timeout: 30_000 });

    if (await report.isVisible().catch(() => false)) {
      await expect(
        page.getByRole("heading", { name: "Your Baseline Report", level: 1 })
      ).toBeVisible();
      await expect(page.getByRole("note", { name: "Medical disclaimer" }).first()).toBeVisible();
    } else {
      await expect(page.getByText(/Baseline Report is on the way/i)).toBeVisible();
      await expect(page.getByText(/more (day|days) to go/i)).toBeVisible();
      await expect(
        page.getByRole("link", { name: /Do today's check-in/i })
      ).toBeVisible();
    }
  });

  test("medication can be added, viewed, and cleaned up", async ({ page }) => {
    const name = uniqueLabel("e2e-med");

    await page.goto("/medications");
    await expect(page.getByRole("heading", { name: "Medications", level: 1 })).toBeVisible();

    await page.getByTestId("medication-add").click();
    await expect(page.getByTestId("medication-add-form")).toBeVisible();

    await page.getByTestId("medication-name").fill(name);
    await page.getByTestId("medication-dosage").fill("10mg");
    await page.getByTestId("medication-save").click();

    const row = page.locator('[data-testid="medication-row"]').filter({ hasText: name });
    await expect(row).toBeVisible({ timeout: 15_000 });
    await expect(row.getByText("10mg")).toBeVisible();
    await expect(row.getByText("Daily")).toBeVisible();

    await page.reload();
    const persisted = page.locator('[data-testid="medication-row"]').filter({
      hasText: name,
    });
    await expect(persisted).toBeVisible({ timeout: 30_000 });
    await persisted.getByRole("button", { name: `Delete ${name}` }).click();
    await expect(persisted).toHaveCount(0, { timeout: 15_000 });
  });
});
