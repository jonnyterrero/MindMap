export {
  ATTRIBUTION_STORAGE_KEY,
  ATTRIBUTION_TOKEN_MAX,
  REFERRER_HOST_MAX,
  type AttributionSnapshot,
} from "./types";

export {
  emptyAttribution,
  hasAttributionSignal,
  mergeFirstTouch,
  parseAttributionJson,
  sanitizeAttributionToken,
  sanitizeReferrerHost,
} from "./sanitize";

export {
  attributionFormFields,
  attributionFromFormData,
  captureAttribution,
  readStoredAttribution,
  rememberReferralCode,
  writeStoredAttribution,
  type CaptureAttributionInput,
} from "./storage";

export {
  DEFAULT_APP_ORIGIN,
  buildReferralSignupUrl,
  normalizeReferralCode,
} from "./referral";
