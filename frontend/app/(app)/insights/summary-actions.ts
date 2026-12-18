"use server";

import { createClient } from "@/lib/supabase-server";
import type { ClinicianSummaryRow } from "./summary-types";

export type {
  SummaryTrajectory,
  SummaryPattern,
  SummaryPersonalPattern,
  SummaryShift,
  SummaryWeeklyTrendDimension,
  SummaryWeeklyTrend,
  SummaryWatchItem,
  SummaryInstrument,
  SummaryCrisis,
  ClinicianSummaryPayload,
  ClinicianSummaryRow,
} from "./summary-types";

export { personalPatternItemKey, shiftItemKey } from "./summary-types";

/**
 * Read-only access to the Tier-0 clinician summary written by the Python batch
 * (`mindmap_ml_summaries`). The app never computes this — it only reads the
 * latest gated, evidence-cited summary for the signed-in user (RLS-scoped).
 */
export async function getLatestClinicianSummary(): Promise<ClinicianSummaryRow | null> {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) return null;

  const { data } = await supabase
    .from("mindmap_ml_summaries")
    .select("id, period_start, period_end, abstained, payload, model_version, created_at")
    .eq("user_id", user.id)
    .order("period_end", { ascending: false })
    .limit(1)
    .maybeSingle();

  return (data as ClinicianSummaryRow | null) ?? null;
}
