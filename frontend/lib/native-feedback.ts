import { Capacitor } from "@capacitor/core";
import { Haptics, ImpactStyle, NotificationType } from "@capacitor/haptics";

/**
 * Native haptic feedback for the Capacitor shell. Every entry point is
 * fire-and-forget: haptics must never throw into a user flow, and on web
 * they are a silent no-op. Adds tangible native value (App Store guideline
 * 4.2) on top of the hosted WebView.
 */
export function hapticsAvailable(): boolean {
  try {
    return Capacitor.isNativePlatform();
  } catch {
    return false;
  }
}

/** Light tap for direct manipulations (option select, toggle). */
export function hapticSelection(): void {
  if (!hapticsAvailable()) return;
  void Haptics.impact({ style: ImpactStyle.Light }).catch(() => undefined);
}

/** Success buzz for completed daily-loop actions (check-in saved, etc.). */
export function hapticSuccess(): void {
  if (!hapticsAvailable()) return;
  void Haptics.notification({ type: NotificationType.Success }).catch(() => undefined);
}
