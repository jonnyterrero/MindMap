import { createClient } from "https://esm.sh/@supabase/supabase-js@2.45.4";

const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!;
const SERVICE_ROLE = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
const ANON_KEY = Deno.env.get("SUPABASE_ANON_KEY") ?? Deno.env.get("SB_PUBLISHABLE_KEY") ?? "";

type Scope = "all" | "entries" | "journal" | "medications" | "routines" | "therapy_sessions" | "goals" | "exports";

const SCOPE_TABLES: Record<Exclude<Scope, "all">, string[]> = {
  entries: ["mindmap_entries"],
  journal: ["mindmap_journal_entries"],
  medications: ["mindmap_medication_adherence", "mindmap_medication_schedule", "mindmap_meds"],
  routines: ["mindmap_entry_routines", "mindmap_routines"],
  therapy_sessions: ["mindmap_therapy_sessions"],
  goals: ["mindmap_goals"],
  exports: ["mindmap_data_exports"],
};

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

Deno.serve(async (req) => {
  if (req.method !== "POST") return jsonResponse({ error: "Method not allowed" }, 405);

  const authHeader = req.headers.get("Authorization") ?? "";
  if (!authHeader.startsWith("Bearer ")) {
    return jsonResponse({ error: "Missing bearer token" }, 401);
  }
  const token = authHeader.slice("Bearer ".length);

  const admin = createClient(SUPABASE_URL, SERVICE_ROLE, { auth: { persistSession: false } });

  let callerId: string | null = null;
  // Prefer CRON_SECRET / service workflows via service role bearer only when
  // explicitly the service key; never treat a user JWT as the API key.
  if (token !== SERVICE_ROLE) {
    if (!ANON_KEY) {
      return jsonResponse({ error: "SUPABASE_ANON_KEY is not configured" }, 500);
    }
    const userClient = createClient(SUPABASE_URL, ANON_KEY, {
      global: { headers: { Authorization: `Bearer ${token}` } },
      auth: { persistSession: false },
    });
    const { data: userData, error: userErr } = await userClient.auth.getUser(token);
    if (userErr || !userData?.user) return jsonResponse({ error: "Invalid token" }, 401);
    callerId = userData.user.id;
  }

  let payload: { request_id?: string };
  try { payload = await req.json(); } catch { return jsonResponse({ error: "Invalid JSON body" }, 400); }
  const requestId = payload.request_id;
  if (!requestId) return jsonResponse({ error: "request_id required" }, 400);

  let claimQuery = admin
    .from("data_deletion_requests")
    .update({ status: "processing", processed_at: new Date().toISOString() })
    .eq("id", requestId)
    .eq("status", "pending")
    .not("confirmed_at", "is", null);
  if (callerId) claimQuery = claimQuery.eq("user_id", callerId);

  const { data: claimed, error: claimErr } = await claimQuery.select("*").single();
  if (claimErr || !claimed) {
    return jsonResponse({ error: "Request not found, not confirmed, or already processed" }, 404);
  }

  const userId = claimed.user_id as string;
  const scope = claimed.scope as Scope;

  try {
    if (scope === "all") {
      const buckets = ["mindmap-exports", "mindmap-private"];
      for (const b of buckets) {
        const { data: list } = await admin.storage.from(b).list(userId, { limit: 1000 });
        if (list && list.length > 0) {
          const paths = list.map((f) => `${userId}/${f.name}`);
          await admin.storage.from(b).remove(paths);
        }
      }
      await admin
        .from("data_shares")
        .update({ is_active: false, revoked_at: new Date().toISOString() })
        .eq("patient_user_id", userId);
      const { error: delUserErr } = await admin.auth.admin.deleteUser(userId);
      if (delUserErr) throw new Error(`auth.deleteUser failed: ${delUserErr.message}`);
    } else {
      const tables = SCOPE_TABLES[scope];
      if (!tables) throw new Error(`Unsupported scope: ${scope}`);
      for (const t of tables) {
        const { error: softErr } = await admin
          .from(t)
          .update({ deleted_at: new Date().toISOString() })
          .eq("user_id", userId)
          .is("deleted_at", null);
        if (softErr) {
          const { error: hardErr } = await admin.from(t).delete().eq("user_id", userId);
          if (hardErr) throw new Error(`Delete failed on ${t}: ${hardErr.message}`);
        }
      }
    }

    await admin
      .from("data_deletion_requests")
      .update({
        status: "completed",
        completed_at: new Date().toISOString(),
        processed_by: callerId ? "user_confirmation" : "service_role",
      })
      .eq("id", requestId);

    await admin.from("security_audit_events").insert({
      actor_user_id: userId,
      target_user_id: userId,
      event_type: "data_deletion_completed",
      table_name: "data_deletion_requests",
      record_id: requestId,
      metadata: { scope },
    });

    return jsonResponse({ ok: true, request_id: requestId, scope });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    await admin
      .from("data_deletion_requests")
      .update({ status: "pending", failure_reason: msg })
      .eq("id", requestId);
    return jsonResponse({ ok: false, error: msg }, 500);
  }
});
