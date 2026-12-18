/**
 * ML training consent helpers (M2.1).
 *
 * Opt-in only, default off. Revocable anytime. Never gates core product
 * features or medical-advice disclaimers. Population training / research
 * export pipelines must filter with these helpers before including a user.
 */

export const ML_TRAINING_CONSENT_TYPE = "ml_training" as const;

/** Database RPC that writes the privacy toggle and consent audit row together. */
export const ML_TRAINING_CONSENT_RPC = "rpc_set_ml_training_consent" as const;

/** Document / policy version prefix; each grant/revoke appends a unique suffix. */
export const ML_TRAINING_CONSENT_VERSION_PREFIX = "1.0";

export type MlTrainingPreferenceRow = {
  ml_training_opt_in: boolean;
} | null;

export type MlTrainingConsentRow = {
  consent_given: boolean;
} | null;

/**
 * Prefer the mutable privacy setting. Fall back to the latest consent_records
 * row for accounts that only have the append-only audit trail. Missing data is
 * always treated as opted out.
 */
export function resolveMlTrainingOptIn(
  preference: MlTrainingPreferenceRow,
  consent: MlTrainingConsentRow,
): boolean {
  return preference?.ml_training_opt_in ?? consent?.consent_given ?? false;
}

/** Build a unique consent_version so append-only grant/revoke rows stay unique. */
export function nextMlTrainingConsentVersion(at: Date = new Date()): string {
  return `${ML_TRAINING_CONSENT_VERSION_PREFIX}/${at.toISOString()}`;
}

export type MlTrainingConsentInsert = {
  user_id: string;
  consent_type: typeof ML_TRAINING_CONSENT_TYPE;
  consent_given: boolean;
  consent_version: string;
  ip_address: null;
};

/** Append-only consent_records payload for an opt-in or revoke. */
export function buildMlTrainingConsentRecord(
  userId: string,
  optedIn: boolean,
  at: Date = new Date(),
): MlTrainingConsentInsert {
  return {
    user_id: userId,
    consent_type: ML_TRAINING_CONSENT_TYPE,
    consent_given: optedIn,
    consent_version: nextMlTrainingConsentVersion(at),
    ip_address: null,
  };
}

/**
 * Filter a list of user ids down to those explicitly opted in for ML training.
 * Users with no preference and no consent record are excluded.
 */
export function filterUserIdsForMlTraining(
  userIds: readonly string[],
  preferenceByUser: ReadonlyMap<string, boolean | undefined>,
  latestConsentByUser: ReadonlyMap<string, boolean | undefined>,
): string[] {
  return userIds.filter((id) =>
    resolveMlTrainingOptIn(
      preferenceByUser.has(id)
        ? { ml_training_opt_in: preferenceByUser.get(id) === true }
        : null,
      latestConsentByUser.has(id)
        ? { consent_given: latestConsentByUser.get(id) === true }
        : null,
    ),
  );
}

export type ExportLikeBundle = {
  userId: string;
  tables: Record<string, unknown[]>;
};

/**
 * Gate a user-owned export bundle for population ML / research use.
 * Returns the bundle only when the user is explicitly opted in; otherwise null.
 * Does not mutate the caller's GDPR self-export path.
 */
export function filterExportBundleForMlTraining(
  bundle: ExportLikeBundle,
  preference: MlTrainingPreferenceRow,
  consent: MlTrainingConsentRow,
): ExportLikeBundle | null {
  if (!resolveMlTrainingOptIn(preference, consent)) return null;
  return bundle;
}
