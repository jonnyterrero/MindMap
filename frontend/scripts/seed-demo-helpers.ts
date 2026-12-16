/**
 * Pure helpers + constraint-aligned constants for scripts/seed-demo.ts.
 * Kept separate so unit tests can import without running the seeder.
 */

/** Matches mindmap_medication_schedule.frequency CHECK (schema.sql). */
export const MED_FREQUENCIES = [
  "Daily",
  "Weekly",
  "Monthly",
  "As Needed",
  "Custom",
] as const;
export type MedFrequency = (typeof MED_FREQUENCIES)[number];

/** Matches mindmap_body_sensations.sensation CHECK (migration 007). */
export const BODY_SENSATIONS = [
  "Pain",
  "Tension",
  "Numbness",
  "Tingling",
  "Burning",
  "Pressure",
  "Throbbing",
  "Aching",
  "Stiffness",
  "Heaviness",
  "Lightness",
  "Warmth",
  "Coldness",
  "Nausea",
] as const;
export type BodySensation = (typeof BODY_SENSATIONS)[number];

/** Matches consent_records.consent_type CHECK (required demo set). */
export const DEMO_CONSENT_TYPES = [
  "terms_of_service",
  "privacy_policy",
  "data_sharing",
] as const;

export const DEMO_MED_FREQUENCY: MedFrequency = "Daily";
export const DEMO_BODY_PART = "Head";
export const DEMO_SENSATION: BodySensation = "Throbbing";

/**
 * Normalize a Postgres `time` value (or HH:MM seed default) to HH:MM:SS.
 * Rejects empty / malformed input so callers fail loudly instead of building
 * invalid ISO timestamps like `2026-12-16T08:00:00:00Z`.
 */
export function normalizePgTime(time: string): string {
  const raw = time.trim();
  const m = /^(\d{1,2}):(\d{2})(?::(\d{2}))?$/.exec(raw);
  if (!m) {
    throw new Error(`Invalid reminder/scheduled time: ${JSON.stringify(time)}`);
  }
  const hh = Number(m[1]);
  const mm = Number(m[2]);
  const ss = m[3] != null ? Number(m[3]) : 0;
  if (hh > 23 || mm > 59 || ss > 59) {
    throw new Error(`Out-of-range time: ${JSON.stringify(time)}`);
  }
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

/** Build a valid UTC ISO timestamp from a calendar date + Postgres time. */
export function takenAtIso(date: string, reminderTime: string): string {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) {
    throw new Error(`Invalid date for taken_at: ${JSON.stringify(date)}`);
  }
  const hhmmss = normalizePgTime(reminderTime);
  const iso = new Date(`${date}T${hhmmss}Z`);
  if (Number.isNaN(iso.getTime())) {
    throw new Error(`Invalid taken_at for ${date} ${reminderTime}`);
  }
  return iso.toISOString();
}

/** SQL literal for taken_at (or null when not taken). */
export function takenAtSqlLiteral(date: string, reminderTime: string, taken: boolean): string {
  if (!taken) return "null";
  return `'${date}T${normalizePgTime(reminderTime)}Z'`;
}
