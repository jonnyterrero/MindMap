"use client";

import { submitSummaryItemFeedback } from "./actions";
import { ClinicianSummaryView } from "./clinician-summary-view";
import type { ClinicianSummaryRow } from "./summary-types";

export function ClinicianSummarySection({
  summary,
  initialFeedback = {},
}: {
  summary: ClinicianSummaryRow | null;
  initialFeedback?: Record<string, boolean>;
}) {
  return (
    <ClinicianSummaryView
      summary={summary}
      initialFeedback={initialFeedback}
      onItemFeedback={async (itemKey, helpful) => {
        await submitSummaryItemFeedback(itemKey, helpful);
      }}
    />
  );
}
