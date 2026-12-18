"use server";

import { createClient, createServiceClient } from "@/lib/supabase-server";
import { revalidatePath } from "next/cache";
import { detectCrisis, CRISIS_RESOURCES, type CrisisSeverity } from "@/lib/crisis-detection";
import { analyzeVoiceTranscript } from "@/lib/voice-sentiment";
import { consumeAiQuota } from "@/lib/ai-rate-limit";
import { isEncryptionEnabled, encryptJournalBodyForUser } from "@/lib/journal-crypto";

export type VoiceSaveResult =
  | { error: string }
  | { success: true; crisis: { severity: CrisisSeverity; eventId: string | null } | null };

/**
 * Persist a transcribed voice note: creates a linked journal entry, stores the
 * voice note, runs sentiment/themes (best-effort) and crisis detection.
 *
 * Encryption note: when JOURNAL_ENCRYPTION_MASTER_KEY is set, the journal
 * entry created here goes through the same envelope encryption as any other
 * journal entry. Per ADR-003 the `mindmap_voice_notes.transcript` column is
 * no longer written -- the linked journal entry is the sole, encrypted home
 * for the transcript, so there is no plaintext duplicate to protect.
 */
export async function saveVoiceNote(
  transcript: string,
  durationSeconds: number,
): Promise<VoiceSaveResult> {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  const text = transcript.trim();
  if (!text) return { error: "Nothing was transcribed." };

  const today = new Date().toISOString().split("T")[0];

  // 1. Journal entry from the transcript. Encrypt the body in-process when
  //    journal encryption is enabled (matches createJournalEntry). Title
  //    stays cleartext -- it's structural, not user-authored content.
  let entryRow: Record<string, unknown> = {
    user_id: user.id,
    entry_date: today,
    title: "Voice note",
    content: text,
    mood_tags: [],
    is_private: true,
  };
  if (isEncryptionEnabled()) {
    const admin = await createServiceClient();
    const patch = await encryptJournalBodyForUser(admin, user.id, text);
    entryRow = { ...entryRow, ...patch };
  }
  const { data: entry, error: entryErr } = await supabase
    .from("mindmap_journal_entries")
    .insert(entryRow)
    .select("id")
    .single();
  if (entryErr) return { error: entryErr.message };
  const entryId = entry.id as string;

  // 2. Crisis detection on the transcript (plaintext we already have).
  const severity = detectCrisis(text);
  let crisis: { severity: CrisisSeverity; eventId: string | null } | null = null;
  if (severity) {
    const { data: ev } = await supabase
      .from("mindmap_crisis_events")
      .insert({
        user_id: user.id,
        severity,
        trigger_source: "voice",
        trigger_content_ref: entryId,
        resources_shown: CRISIS_RESOURCES.map((r) => r.label),
      })
      .select("id")
      .single();
    crisis = { severity, eventId: (ev?.id as string) ?? null };
  }

  // 3. Sentiment + themes (best-effort; skipped silently once the daily
  //    quota is spent or the quota RPC is unavailable — fail closed so we
  //    never call Anthropic unbounded. The note itself always saves).
  let sentiment: number | null = null;
  let themes: string[] = [];
  try {
    const quotaCheck = await consumeAiQuota(supabase, "voice_sentiment");
    if (quotaCheck.allowed && !quotaCheck.unavailable) {
      const a = await analyzeVoiceTranscript(text);
      sentiment = a.sentiment;
      themes = a.themes;
    }
  } catch {
    // analysis is optional
  }

  // 4. Voice note row (no audio file stored — Web Speech transcribes live).
  //    Per ADR-003 we do NOT store the transcript here: the linked journal
  //    entry (entryId) is its sole, already-encrypted home. Writing it again
  //    would be a redundant plaintext copy. We keep the metadata only.
  await supabase.from("mindmap_voice_notes").insert({
    user_id: user.id,
    entry_id: entryId,
    storage_path: `webspeech://${Date.now()}`,
    duration_seconds: Math.round(durationSeconds),
    transcript: null,
    transcript_status: "complete",
    sentiment_score: sentiment,
    themes,
  });

  // 5. Tag the journal entry with detected themes. Only touches mood_tags,
  //    so the encryption exclusivity CHECK is unaffected.
  if (themes.length > 0) {
    await supabase.from("mindmap_journal_entries").update({ mood_tags: themes }).eq("id", entryId);
  }

  revalidatePath("/journal");
  return { success: true, crisis };
}
