"use server";

import { createClient } from "@/lib/supabase-server";
import { revalidatePath } from "next/cache";
import { buildReportForUser, type BuiltReport } from "@/lib/report-core";
import { AnalyticsEvent } from "@/lib/analytics-events";
import { captureServerEvent } from "@/lib/analytics-server";
import { consumeAiQuota, aiQuotaDenial } from "@/lib/ai-rate-limit";

export type ReportRow = BuiltReport;

export async function getReports(): Promise<ReportRow[]> {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return [];
  const { data } = await supabase
    .from("mindmap_ai_reports")
    .select("id, report_type, period_start, period_end, summary_markdown, key_insights, generated_at")
    .eq("user_id", user.id)
    .order("period_start", { ascending: false })
    .limit(24);
  return (data as ReportRow[] | null) ?? [];
}

export async function generateReport(
  reportType: "weekly" | "monthly",
): Promise<{ error: string } | { report: ReportRow }> {
  const supabase = await createClient();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return { error: "Not authenticated" };

  // Daily per-user quota (cost/abuse guardrail). Fail closed on RPC errors.
  const quotaCheck = await consumeAiQuota(supabase, "report");
  const denial = aiQuotaDenial(quotaCheck, "report");
  if (denial) {
    return { error: denial.message };
  }

  const result = await buildReportForUser(supabase, user.id, reportType);
  if ("error" in result) return { error: result.error };
  if ("skipped" in result) return { error: "Report already generated for this period." };

  revalidatePath("/reports");
  await captureServerEvent(user.id, AnalyticsEvent.ReportGenerated, {
    report_type: reportType,
  });
  return { report: result.report };
}
