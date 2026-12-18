/**
 * Capacitor push token registration → device_push_tokens.
 *
 * Only runs on native after notification permission + push opt-in.
 * Android tokens are FCM; iOS tokens from @capacitor/push-notifications
 * are APNs device tokens unless the native shell uses Firebase Messaging
 * (preferred — see docs/REMINDERS.md).
 */
import { Capacitor } from "@capacitor/core";
import { PushNotifications } from "@capacitor/push-notifications";

export type PushRegistration = {
  token: string;
  platform: "ios" | "android";
  provider: "fcm" | "apns";
};

export function canRegisterPushNotifications(): boolean {
  return Capacitor.isNativePlatform();
}

export function platformForPush(): "ios" | "android" | null {
  const p = Capacitor.getPlatform();
  if (p === "ios" || p === "android") return p;
  return null;
}

/** Map Capacitor platform → device_push_tokens.provider. */
export function providerForPlatform(platform: "ios" | "android"): "fcm" | "apns" {
  // Android always FCM. iOS: Capacitor returns the APNs device token unless
  // Firebase Messaging is wired in the native project; store as apns and let
  // the server send via APNs (or ask the owner to use FCM tokens).
  return platform === "android" ? "fcm" : "apns";
}

/**
 * Request permission and resolve with the device push token once.
 * Returns null when permission denied or not native.
 */
export async function registerNativePushToken(): Promise<PushRegistration | null> {
  if (!canRegisterPushNotifications()) return null;
  const platform = platformForPush();
  if (!platform) return null;

  let perm = await PushNotifications.checkPermissions();
  if (perm.receive === "prompt") {
    perm = await PushNotifications.requestPermissions();
  }
  if (perm.receive !== "granted") return null;

  return new Promise((resolve) => {
    let settled = false;
    const finish = (value: PushRegistration | null) => {
      if (settled) return;
      settled = true;
      void PushNotifications.removeAllListeners();
      resolve(value);
    };

    const timer = setTimeout(() => finish(null), 12_000);

    void PushNotifications.addListener("registration", (token) => {
      clearTimeout(timer);
      finish({
        token: token.value,
        platform,
        provider: providerForPlatform(platform),
      });
    });

    void PushNotifications.addListener("registrationError", () => {
      clearTimeout(timer);
      finish(null);
    });

    void PushNotifications.register().catch(() => {
      clearTimeout(timer);
      finish(null);
    });
  });
}
