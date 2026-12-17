import { expect, type Page } from "@playwright/test";

async function answerYesNo(page: Page, question: string, answer: "Yes" | "No") {
  const section = page.locator("div.space-y-2").filter({ hasText: question });
  if (!(await section.first().isVisible().catch(() => false))) return;
  await section.first().getByRole("button", { name: answer, exact: true }).click();
}

/**
 * Optionally fills common guided-check-in cards when present.
 * Completing a check-in does not require answers — this just makes the
 * path more realistic without failing when a card is disabled for the user.
 */
export async function fillGuidedCheckInIfPresent(page: Page) {
  const sleepHours = page.getByRole("group", { name: "Hours of sleep" });
  if (await sleepHours.isVisible().catch(() => false)) {
    await sleepHours.getByRole("button", { name: "7", exact: true }).click();
  }

  const sleepQuality = page.getByRole("group", { name: "Sleep quality" });
  if (await sleepQuality.isVisible().catch(() => false)) {
    await sleepQuality.getByRole("button", { name: "4", exact: true }).click();
  }

  await answerYesNo(page, "Anxiety high today?", "No");
  await answerYesNo(page, "Mood low today?", "No");
  await answerYesNo(page, "Focus good today?", "Yes");
  await answerYesNo(page, "Migraine today?", "No");

  const productivity = page.getByRole("group", { name: "Productivity" });
  if (await productivity.isVisible().catch(() => false)) {
    await productivity.getByRole("button", { name: "75%", exact: true }).click();
  }
}

export async function completeDailyCheckIn(page: Page) {
  await page.goto("/today");
  await expect(page).toHaveURL(/\/today$/);
  await expect(page.getByTestId("complete-checkin")).toBeVisible();

  await fillGuidedCheckInIfPresent(page);

  await page.getByTestId("complete-checkin").click();
  await expect(page.getByTestId("checkin-complete")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Check-in complete")).toBeVisible();
}
