import assert from "node:assert/strict";
import test from "node:test";
import {
  ML_TRAINING_CONSENT_RPC,
  ML_TRAINING_CONSENT_TYPE,
  ML_TRAINING_CONSENT_VERSION_PREFIX,
  buildMlTrainingConsentRecord,
  filterExportBundleForMlTraining,
  filterUserIdsForMlTraining,
  nextMlTrainingConsentVersion,
  resolveMlTrainingOptIn,
} from "../lib/ml-training-consent";

test("settings writes go through the atomic ml_training consent RPC", () => {
  assert.equal(ML_TRAINING_CONSENT_RPC, "rpc_set_ml_training_consent");
});

test("ml training defaults off when no preference or consent exists", () => {
  assert.equal(resolveMlTrainingOptIn(null, null), false);
});

test("consent log is used before a settings row exists", () => {
  assert.equal(resolveMlTrainingOptIn(null, { consent_given: true }), true);
  assert.equal(resolveMlTrainingOptIn(null, { consent_given: false }), false);
});

test("mutable privacy setting overrides historical consent (opt-in)", () => {
  assert.equal(
    resolveMlTrainingOptIn(
      { ml_training_opt_in: true },
      { consent_given: false },
    ),
    true,
  );
});

test("mutable privacy setting overrides historical consent (revoke)", () => {
  assert.equal(
    resolveMlTrainingOptIn(
      { ml_training_opt_in: false },
      { consent_given: true },
    ),
    false,
  );
});

test("buildMlTrainingConsentRecord writes append-only grant/revoke rows", () => {
  const at = new Date("2026-03-18T12:00:00.000Z");
  const grant = buildMlTrainingConsentRecord("user-a", true, at);
  const revoke = buildMlTrainingConsentRecord("user-a", false, at);

  assert.equal(grant.consent_type, ML_TRAINING_CONSENT_TYPE);
  assert.equal(grant.consent_given, true);
  assert.equal(revoke.consent_given, false);
  assert.equal(grant.consent_version, `${ML_TRAINING_CONSENT_VERSION_PREFIX}/2026-03-18T12:00:00.000Z`);
  assert.equal(revoke.consent_version, grant.consent_version);
  assert.equal(grant.ip_address, null);
});

test("nextMlTrainingConsentVersion is unique across distinct timestamps", () => {
  const a = nextMlTrainingConsentVersion(new Date("2026-03-18T12:00:00.000Z"));
  const b = nextMlTrainingConsentVersion(new Date("2026-03-18T12:00:01.000Z"));
  assert.notEqual(a, b);
  assert.ok(a.startsWith(`${ML_TRAINING_CONSENT_VERSION_PREFIX}/`));
});

test("filterUserIdsForMlTraining keeps only explicit opt-ins", () => {
  const prefs = new Map<string, boolean | undefined>([
    ["u1", true],
    ["u2", false],
  ]);
  const consents = new Map<string, boolean | undefined>([
    ["u3", true],
    ["u4", false],
  ]);

  assert.deepEqual(
    filterUserIdsForMlTraining(["u1", "u2", "u3", "u4", "u5"], prefs, consents),
    ["u1", "u3"],
  );
});

test("filterExportBundleForMlTraining gates population ML use of a bundle", () => {
  const bundle = {
    userId: "user-a",
    tables: { mindmap_entries: [{ id: 1 }] },
  };

  assert.equal(
    filterExportBundleForMlTraining(bundle, null, null),
    null,
  );
  assert.equal(
    filterExportBundleForMlTraining(bundle, { ml_training_opt_in: false }, null),
    null,
  );
  assert.deepEqual(
    filterExportBundleForMlTraining(bundle, { ml_training_opt_in: true }, null),
    bundle,
  );
  assert.deepEqual(
    filterExportBundleForMlTraining(bundle, null, { consent_given: true }),
    bundle,
  );
});
