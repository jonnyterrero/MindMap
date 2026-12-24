/**
 * Connectivity source selection. In the Capacitor shell, WKWebView's
 * `navigator.onLine` / window online events are unreliable, so the native
 * Network plugin is the source of truth; on web the browser events win.
 * Pure helpers — the wiring lives in `hooks/use-offline-sync.ts`.
 */
export type ConnectivitySource = "capacitor-network" | "web-events";

export function connectivitySource(isNativePlatform: boolean): ConnectivitySource {
  return isNativePlatform ? "capacitor-network" : "web-events";
}

/** Map a Capacitor NetworkStatus (or a failed/absent read) to a boolean. */
export function connectedFromNetworkStatus(
  status: { connected?: unknown } | null | undefined,
): boolean {
  return status?.connected === true;
}
