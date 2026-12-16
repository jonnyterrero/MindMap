#!/usr/bin/env node
/**
 * Dry-run verifier for account export + deletion cascade expectations.
 *
 * Default mode (no flags): prints the expected cascade / export contract and
 * exits 0 — safe offline check used by CI / unit tests.
 *
 * --live: creates a throwaway user, inserts PHI-like rows, runs export-shaped
 * selects, deletes the auth user, and asserts cascades. Requires
 * NEXT_PUBLIC_SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY. Never pass --live
 * against production with a real account.
 *
 * Usage:
 *   node --import ./scripts/ts-resolve-hook.mjs scripts/dry-run-export-deletion.ts
 *   node --import ./scripts/ts-resolve-hook.mjs scripts/dry-run-export-deletion.ts --live
 */
/* eslint-disable no-console */

import { createClient } from "@supabase/supabase-js";

/** Tables the Settings export path is expected to include (user_id keyed). */
export const EXPECTED_EXPORT_TABLES = [
  "mindmap_entries",
  "mindmap_journal_entries",
  "mindmap_goals",
  "mindmap_therapy_sessions",
  "mindmap_triggers",
  "mindmap_reminders",
  "mindmap_medication_schedule",
  "mindmap_insights",
  "mindmap_predictions",
  "mindmap_weather_daily",
  "mindmap_ai_conversations",
  "mindmap_ai_reports",
  "mindmap_crisis_events",
  "mindmap_wearable_sources",
  "mindmap_wearable_data",
  "mindmap_voice_notes",
  "consent_records",
  "user_privacy_settings",
] as const;

/** Child tables that must CASCADE when auth.users row is deleted (migration 026 + schema). */
export const EXPECTED_CASCADE_TABLES = [
  "mindmap_entries",
  "mindmap_journal_entries",
  "mindmap_insights",
  "consent_records",
] as const;

/** Audit table that must SET NULL on user_id (migration 026). */
export const DELETION_AUDIT_TABLE = "data_deletion_requests";

export function describeExportContract(): string {
  return [
    "Export contract (dry-run):",
    `- profiles (keyed by id)`,
    ...EXPECTED_EXPORT_TABLES.map((t) => `- ${t} (keyed by user_id)`),
    "- Journal bodies decrypted to plaintext for the owning user when encryption is on",
  ].join("\n");
}

export function describeDeletionContract(): string {
  return [
    "Deletion cascade contract (dry-run):",
    ...EXPECTED_CASCADE_TABLES.map((t) => `- ${t}: ON DELETE CASCADE`),
    `- ${DELETION_AUDIT_TABLE}: ON DELETE SET NULL (retained_metadata keeps deleted_user_id)`,
  ].join("\n");
}

async function liveDryRun(): Promise<void> {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL || process.env.SUPABASE_URL;
  const serviceKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url || !serviceKey) {
    console.error("Set NEXT_PUBLIC_SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY for --live.");
    process.exit(1);
  }

  const admin = createClient(url, serviceKey, {
    auth: { autoRefreshToken: false, persistSession: false },
  });

  const email = `dryrun-delete-${Date.now()}@example.com`;
  const password = `DryRun-${Math.random().toString(36).slice(2)}-Aa1`;

  console.log("Creating throwaway user…");
  const { data: created, error: createErr } = await admin.auth.admin.createUser({
    email,
    password,
    email_confirm: true,
  });
  if (createErr || !created.user) {
    console.error("createUser failed:", createErr?.message);
    process.exit(1);
  }
  const userId = created.user.id;
  console.log(`user_id=${userId} (email redacted)`);

  try {
    const entryIns = await admin.from("mindmap_entries").insert({
      user_id: userId,
      entry_date: new Date().toISOString().slice(0, 10),
      mood_valence: 5,
    });
    if (entryIns.error) {
      console.error("fixture mindmap_entries insert failed:", entryIns.error.message);
      process.exit(1);
    }
    const journalIns = await admin.from("mindmap_journal_entries").insert({
      user_id: userId,
      entry_date: new Date().toISOString().slice(0, 10),
      content: "dry-run journal — delete me",
      encryption_algo: "none",
    });
    if (journalIns.error) {
      console.error("fixture journal insert failed:", journalIns.error.message);
      process.exit(1);
    }
    // Schema uses `scope` (not request_type) — see migration 002 / schema.sql.
    const auditIns = await admin
      .from("data_deletion_requests")
      .insert({
        user_id: userId,
        scope: "all",
        status: "pending",
        reason: "dry-run export/deletion script",
        retained_metadata: { deleted_user_id: userId, dry_run: true },
      })
      .select("id")
      .single();
    if (auditIns.error || !auditIns.data) {
      console.error(
        "fixture data_deletion_requests insert failed:",
        auditIns.error?.message ?? "no row",
      );
      process.exit(1);
    }
    const auditId = auditIns.data.id as string;

    // Export-shaped read
    for (const table of EXPECTED_EXPORT_TABLES) {
      const { error } = await admin.from(table).select("id").eq("user_id", userId).limit(1);
      if (error && !/does not exist|schema cache/i.test(error.message)) {
        console.warn(`export probe ${table}: ${error.message}`);
      }
    }

    const { error: delErr } = await admin.auth.admin.deleteUser(userId);
    if (delErr) {
      console.error("deleteUser failed:", delErr.message);
      process.exit(1);
    }

    for (const table of EXPECTED_CASCADE_TABLES) {
      const { count, error } = await admin
        .from(table)
        .select("id", { count: "exact", head: true })
        .eq("user_id", userId);
      if (error) {
        console.warn(`cascade check ${table}: ${error.message}`);
        continue;
      }
      if ((count ?? 0) !== 0) {
        console.error(`FAIL: ${table} still has ${count} rows for deleted user`);
        process.exit(1);
      }
      console.log(`ok cascade: ${table} empty`);
    }

    const { data: audit, error: auditErr } = await admin
      .from(DELETION_AUDIT_TABLE)
      .select("id, user_id, retained_metadata")
      .eq("id", auditId)
      .maybeSingle();
    if (auditErr) {
      console.error(`audit check failed: ${auditErr.message}`);
      process.exit(1);
    }
    if (!audit) {
      console.error("FAIL: data_deletion_requests audit row missing after delete");
      process.exit(1);
    }
    if (audit.user_id !== null) {
      console.error("FAIL: data_deletion_requests.user_id should be NULL after delete");
      process.exit(1);
    }
    console.log("ok audit: data_deletion_requests retained with nulled user_id");

    console.log("Live dry-run passed.");
  } catch (e) {
    console.error(e);
    try {
      await admin.auth.admin.deleteUser(userId);
    } catch {
      /* best effort */
    }
    process.exit(1);
  }
}

async function main() {
  const live = process.argv.includes("--live");
  console.log(describeExportContract());
  console.log("");
  console.log(describeDeletionContract());
  if (!live) {
    console.log("\nMODE: offline dry-run (pass --live to exercise a throwaway account).");
    process.exit(0);
  }
  console.log("\nMODE: live throwaway account");
  await liveDryRun();
}

const isMain =
  typeof process !== "undefined" &&
  process.argv[1] &&
  /dry-run-export-deletion\.ts$/.test(process.argv[1]);

if (isMain) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
