import { test } from "node:test";
import assert from "node:assert/strict";
import {
  LAPSE_NUDGE_SUBJECT,
  RETENTION_EMAIL_BANNED_WORDS,
  WEEKLY_RECAP_SUBJECT,
  retentionEmailBody,
} from "../lib/retention/email-copy";
import { computeConsistency } from "../lib/retention/consistency";
import {
  ALL_MILESTONE_DAYS,
  day7SnapshotBody,
  milestoneContent,
  upcomingMilestoneContent,
} from "../lib/retention/milestones";

const GUILT_WORDS = ["streak", "lost", "broke", "missed", "failed"] as const;

function assertNoBanned(blob: string, extra: readonly string[] = []) {
  const lower = blob.toLowerCase();
  for (const word of [...GUILT_WORDS, ...extra]) {
    assert.equal(
      lower.includes(word.toLowerCase()),
      false,
      `banned word "${word}" found in: ${blob.slice(0, 200)}`,
    );
  }
}

test("retention email subjects match product copy and stay PHI-free", () => {
  assert.equal(
    LAPSE_NUDGE_SUBJECT,
    "Your MindMap check-in is here when you're ready",
  );
  assert.equal(WEEKLY_RECAP_SUBJECT, "Your weekly MindMap note is ready");
  assertNoBanned(LAPSE_NUDGE_SUBJECT, RETENTION_EMAIL_BANNED_WORDS);
  assertNoBanned(WEEKLY_RECAP_SUBJECT, RETENTION_EMAIL_BANNED_WORDS);
});

test("retention email bodies never include mood, symptoms, journal, scores, or meds", () => {
  for (const kind of ["lapse_nudge", "weekly_recap"] as const) {
    const copy = retentionEmailBody({
      kind,
      appOrigin: "https://getmindmapplus.app",
      unsubscribeUrl:
        "https://getmindmapplus.app/api/email/unsubscribe?token=abc",
    });
    const blob = `${copy.subject}\n${copy.text}\n${copy.html}`;
    assertNoBanned(blob, [...RETENTION_EMAIL_BANNED_WORDS]);
    assert.match(copy.text, /Unsubscribe:/i);
    assert.match(copy.html, /unsubscribe/i);
    // No numeric scores / clinical scales.
    assert.doesNotMatch(blob, /\b(mood|anxiety|depression)\b/i);
    assert.doesNotMatch(blob, /\b(medication|prescription|symptom)\b/i);
  }
});

test("weekly recap email CTA opens /recap (not /home)", () => {
  const copy = retentionEmailBody({
    kind: "weekly_recap",
    appOrigin: "https://getmindmapplus.app",
    unsubscribeUrl:
      "https://getmindmapplus.app/api/email/unsubscribe?token=abc",
  });
  assert.match(copy.text, /getmindmapplus\.app\/recap/);
  assert.match(copy.html, /href="https:\/\/getmindmapplus\.app\/recap"/);
  assert.doesNotMatch(copy.text, /\/home/);
  assert.doesNotMatch(copy.html, /\/home/);
});

test("milestone and consistency user-facing copy avoids guilt and clinical overclaim", () => {
  for (const day of ALL_MILESTONE_DAYS) {
    const c = milestoneContent(day, {
      checkInsThisWeek: 4,
      avgSleepHours: 7,
      avgSleepQuality: 4,
    });
    assertNoBanned(`${c.title} ${c.body}`);
    const upcoming = upcomingMilestoneContent(day);
    assertNoBanned(`${upcoming.title} ${upcoming.body}`);
  }
  const snap = day7SnapshotBody({
    checkInsThisWeek: 4,
    avgSleepHours: 7,
    avgSleepQuality: 4,
  });
  assert.match(snap, /not a pattern or medical conclusion/i);
  assertNoBanned(snap, GUILT_WORDS);

  const consistency = computeConsistency(
    ["2026-10-14", "2026-10-13"],
    "2026-10-14",
  );
  assertNoBanned(`${consistency.countLine} ${consistency.statusLine}`);
});
