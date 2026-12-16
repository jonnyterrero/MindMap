import { test } from "node:test";
import assert from "node:assert/strict";
import {
  EXPECTED_CASCADE_TABLES,
  EXPECTED_EXPORT_TABLES,
  DELETION_AUDIT_TABLE,
  describeDeletionContract,
  describeExportContract,
} from "../scripts/dry-run-export-deletion";

test("export contract lists journal + check-in tables", () => {
  assert.ok(EXPECTED_EXPORT_TABLES.includes("mindmap_journal_entries"));
  assert.ok(EXPECTED_EXPORT_TABLES.includes("mindmap_entries"));
  assert.ok(EXPECTED_EXPORT_TABLES.includes("consent_records"));
  const text = describeExportContract();
  assert.match(text, /Export contract/);
  assert.match(text, /mindmap_journal_entries/);
});

test("deletion cascade contract matches migration 026 intent", () => {
  assert.ok(EXPECTED_CASCADE_TABLES.includes("mindmap_insights"));
  assert.ok(EXPECTED_CASCADE_TABLES.includes("consent_records"));
  assert.equal(DELETION_AUDIT_TABLE, "data_deletion_requests");
  const text = describeDeletionContract();
  assert.match(text, /ON DELETE CASCADE/);
  assert.match(text, /SET NULL/);
});
