// Edge function: process-export
// Builds a data export file for a single mindmap_data_exports row,
// uploads it to the mindmap-exports private bucket, and updates the row
// with a signed download URL.
//
// Auth: requires a valid JWT. The export's user_id must match the JWT subject
// unless the caller is the service role.
//
// Request body: { export_id: uuid }

import { createClient } from "https://esm.sh/@supabase/supabase-js@2.45.4";

const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!;
const SERVICE_ROLE = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
const ANON_KEY = Deno.env.get("SUPABASE_ANON_KEY") ?? Deno.env.get("SB_PUBLISHABLE_KEY") ?? "";
const SIGNED_URL_TTL_SECONDS = 60 * 60;
const RETENTION_DAYS = 7;

type ExportRow = {
  id: string;
  user_id: string;
  export_type: "CSV" | "JSON" | "PDF" | "Full Backup";
  date_range_start: string | null;
  date_range_end: string | null;
  export_status: string;
};

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function toCsv(rows: Record<string, unknown>[]): string {
  if (rows.length === 0) return "";
  const headers = Object.keys(rows[0]);
  const escape = (v: unknown) => {
    if (v === null || v === undefined) return "";
    const s = typeof v === "string" ? v : JSON.stringify(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [headers.join(",")];
  for (const r of rows) lines.push(headers.map((h) => escape(r[h])).join(","));
  return lines.join("\n");
}

Deno.serve(async (req) => {
  if (req.method !== "POST") return jsonResponse({ error: "Method not allowed" }, 405);

  const authHeader = req.headers.get("Authorization") ?? "";
  if (!authHeader.startsWith("Bearer ")) {
    return jsonResponse({ error: "Missing bearer token" }, 401);
  }

  const userJwt = authHeader.slice("Bearer ".length);
  if (!ANON_KEY) {
    return jsonResponse({ error: "SUPABASE_ANON_KEY is not configured" }, 500);
  }
  const userClient = createClient(SUPABASE_URL, ANON_KEY, {
    global: { headers: { Authorization: `Bearer ${userJwt}` } },
    auth: { persistSession: false },
  });
  const { data: userData, error: userErr } = await userClient.auth.getUser(userJwt);
  if (userErr || !userData?.user) {
    return jsonResponse({ error: "Invalid token" }, 401);
  }
  const callerId = userData.user.id;

  let payload: { export_id?: string };
  try {
    payload = await req.json();
  } catch {
    return jsonResponse({ error: "Invalid JSON body" }, 400);
  }
  const exportId = payload.export_id;
  if (!exportId) return jsonResponse({ error: "export_id required" }, 400);

  const admin = createClient(SUPABASE_URL, SERVICE_ROLE, {
    auth: { persistSession: false },
  });

  const { data: claimed, error: claimErr } = await admin
    .from("mindmap_data_exports")
    .update({ export_status: "processing", started_at: new Date().toISOString() })
    .eq("id", exportId)
    .eq("user_id", callerId)
    .eq("export_status", "pending")
    .select("*")
    .single();

  if (claimErr || !claimed) {
    return jsonResponse({ error: "Export not found or not pending" }, 404);
  }
  const row = claimed as ExportRow;

  try {
    const dateFilter = (table: string, col: string) => {
      let q = admin.from(table).select("*").eq("user_id", row.user_id);
      if (row.date_range_start) q = q.gte(col, row.date_range_start);
      if (row.date_range_end) q = q.lte(col, row.date_range_end);
      return q;
    };

    // Owner-scoped tables first; child rows (meds / body / adherence) have no
    // user_id and must be filtered through those parents (service role bypasses RLS).
    // consent_records + user_privacy_settings are included so the user's own
    // GDPR/CCPA export reflects optional consents (e.g. ml_training). This is
    // NOT an ML training export — population training pipelines must still
    // filter to users with an explicit ml_training opt-in.
    const [entries, journal, schedule, routines, therapy, goals, triggers, insights, consents, privacy] =
      await Promise.all([
        dateFilter("mindmap_entries", "entry_date").order("entry_date", { ascending: true }),
        dateFilter("mindmap_journal_entries", "entry_date").order("entry_date", { ascending: true }),
        admin.from("mindmap_medication_schedule").select("*").eq("user_id", row.user_id),
        admin.from("mindmap_routines").select("*").eq("user_id", row.user_id),
        dateFilter("mindmap_therapy_sessions", "session_date").order("session_date", { ascending: true }),
        admin.from("mindmap_goals").select("*").eq("user_id", row.user_id),
        admin.from("mindmap_triggers").select("*").eq("user_id", row.user_id),
        admin.from("mindmap_insights").select("*").eq("user_id", row.user_id),
        admin.from("consent_records").select("*").eq("user_id", row.user_id).order("created_at", { ascending: true }),
        admin.from("user_privacy_settings").select("*").eq("user_id", row.user_id),
      ]);

    const entryIds = ((entries.data ?? []) as { id: string }[]).map((e) => e.id);
    const scheduleIds = ((schedule.data ?? []) as { id: string }[]).map((s) => s.id);
    const emptyChild = { data: [] as Record<string, unknown>[] };

    const [meds, adherence, body] = await Promise.all([
      entryIds.length > 0
        ? admin.from("mindmap_meds").select("*").in("entry_id", entryIds)
        : Promise.resolve(emptyChild),
      scheduleIds.length > 0
        ? admin
          .from("mindmap_medication_adherence")
          .select("*")
          .in("medication_schedule_id", scheduleIds)
        : Promise.resolve(emptyChild),
      entryIds.length > 0
        ? admin.from("mindmap_body_sensations").select("*").in("entry_id", entryIds)
        : Promise.resolve(emptyChild),
    ]);

    const bundle = {
      schema_version: 1,
      exported_at: new Date().toISOString(),
      user_id: row.user_id,
      date_range: { start: row.date_range_start, end: row.date_range_end },
      disclaimer:
        "Exported from MindMap. For self-tracking only. Not a medical record.",
      data: {
        entries: entries.data ?? [],
        journal_entries: journal.data ?? [],
        medications: meds.data ?? [],
        medication_schedule: schedule.data ?? [],
        medication_adherence: adherence.data ?? [],
        routines: routines.data ?? [],
        therapy_sessions: therapy.data ?? [],
        goals: goals.data ?? [],
        triggers: triggers.data ?? [],
        insights: insights.data ?? [],
        body_sensations: body.data ?? [],
        consent_records: consents.data ?? [],
        user_privacy_settings: privacy.data ?? [],
      },
    };

    let fileBytes: Uint8Array;
    let contentType: string;
    let extension: string;

    if (row.export_type === "CSV") {
      const csv = toCsv((bundle.data.entries as Record<string, unknown>[]) ?? []);
      fileBytes = new TextEncoder().encode(csv);
      contentType = "text/csv";
      extension = "csv";
    } else {
      fileBytes = new TextEncoder().encode(JSON.stringify(bundle, null, 2));
      contentType = "application/json";
      extension = "json";
    }

    const storagePath = `${row.user_id}/${row.id}.${extension}`;
    const { error: upErr } = await admin.storage
      .from("mindmap-exports")
      .upload(storagePath, fileBytes, { contentType, upsert: true });
    if (upErr) throw new Error(`Storage upload failed: ${upErr.message}`);

    const { data: signed, error: signErr } = await admin.storage
      .from("mindmap-exports")
      .createSignedUrl(storagePath, SIGNED_URL_TTL_SECONDS);
    if (signErr || !signed) {
      throw new Error(`Signed URL failed: ${signErr?.message ?? "unknown"}`);
    }

    const expiresAt = new Date(Date.now() + RETENTION_DAYS * 24 * 60 * 60 * 1000).toISOString();
    await admin
      .from("mindmap_data_exports")
      .update({
        export_status: "completed",
        storage_path: storagePath,
        download_url: signed.signedUrl,
        file_size_bytes: fileBytes.byteLength,
        expires_at: expiresAt,
        completed_at: new Date().toISOString(),
      })
      .eq("id", row.id);

    await admin.from("security_audit_events").insert({
      actor_user_id: row.user_id,
      target_user_id: row.user_id,
      event_type: "data_export_completed",
      table_name: "mindmap_data_exports",
      record_id: row.id,
      metadata: { format: row.export_type, size_bytes: fileBytes.byteLength },
    });

    return jsonResponse({
      ok: true,
      export_id: row.id,
      download_url: signed.signedUrl,
      expires_at: expiresAt,
      size_bytes: fileBytes.byteLength,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    await admin
      .from("mindmap_data_exports")
      .update({
        export_status: "failed",
        error_message: msg,
        completed_at: new Date().toISOString(),
      })
      .eq("id", row.id);
    return jsonResponse({ ok: false, error: msg }, 500);
  }
});
