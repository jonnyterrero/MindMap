"use client";

import { useEffect } from "react";
import { getReminders } from "@/app/(app)/settings/reminder-actions";
import {
  getPushNotificationOptIn,
  hasActivePushToken,
  upsertDevicePushToken,
} from "@/app/(app)/settings/push-token-actions";
import {
  canScheduleDeviceNotifications,
  ensureNotificationPermission,
  syncDeviceNotifications,
} from "@/lib/notifications";
import {
  canRegisterPushNotifications,
  registerNativePushToken,
} from "@/lib/push-tokens";

/**
 * On native (Capacitor) launches:
 * 1. Refresh the push token only when the user already opted in to push.
 * 2. Sync local notification schedules, skipping them when server push is live
 *    so the same reminder never double-fires.
 * No-ops on the web. Renders nothing.
 */
export function NotificationsBootstrap() {
  useEffect(() => {
    if (!canScheduleDeviceNotifications() && !canRegisterPushNotifications()) {
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const reminders = await getReminders();
        if (cancelled) return;

        const pushOptIn = await getPushNotificationOptIn();
        let hasToken = await hasActivePushToken();

        // Token refresh must not flip consent. Only register when already opted in.
        if (pushOptIn && canRegisterPushNotifications()) {
          const granted = await ensureNotificationPermission();
          if (granted && !cancelled) {
            const registration = await registerNativePushToken();
            if (registration && !cancelled) {
              const result = await upsertDevicePushToken({
                token: registration.token,
                platform: registration.platform,
                provider: registration.provider,
              });
              if (!("error" in result)) hasToken = true;
            }
          }
        }

        if (cancelled || reminders.length === 0) return;
        const granted = await ensureNotificationPermission();
        if (granted && !cancelled) {
          await syncDeviceNotifications(reminders, {
            pushOptIn,
            hasActivePushToken: hasToken,
          });
        }
      } catch {
        // Never let notification sync break app startup.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  return null;
}
