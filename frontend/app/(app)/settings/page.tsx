import { getAnalyticsPreference, getMlTrainingPreference, getProfile } from "./actions";
import { SettingsForm } from "./settings-form";
import { AppearanceSettings } from "./appearance-settings";
import { WeatherSettings } from "./weather-settings";
import { AiSettings } from "./ai-settings";
import { WearableSettings } from "./wearable-settings";
import { ProviderSharing } from "./provider-sharing";
import { DataPrivacy } from "./data-privacy";
import { getMyRole, getMyGrants } from "@/app/(app)/provider/actions";
import { getWearableSources, getRecentMetrics } from "./wearable-actions";
import { getReminders } from "./reminder-actions";
import { ReminderSettings } from "./reminder-settings";
import { MedicalDisclaimer } from "@/components/medical-disclaimer";

export default async function SettingsPage() {
  const [profile, role, grants, sources, metrics, reminders, analyticsEnabled, mlTrainingEnabled] =
    await Promise.all([
      getProfile(),
      getMyRole(),
      getMyGrants(),
      getWearableSources(),
      getRecentMetrics(),
      getReminders(),
      getAnalyticsPreference(),
      getMlTrainingPreference(),
    ]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Settings</h1>
        <p className="text-muted-foreground">
          Manage your profile and account preferences.
        </p>
      </div>
      <SettingsForm profile={profile} />
      <ReminderSettings reminders={reminders} />
      <AppearanceSettings />
      <WeatherSettings
        enabled={Boolean(profile?.weather_enabled)}
        label={(profile?.weather_label as string | null) ?? null}
      />
      <WearableSettings sources={sources} recentMetrics={metrics} />
      <AiSettings enabled={Boolean(profile?.ai_reflection_enabled)} />
      <ProviderSharing grants={grants} isProvider={role === "provider"} />
      <DataPrivacy
        analyticsEnabled={analyticsEnabled}
        mlTrainingEnabled={mlTrainingEnabled}
      />
      <MedicalDisclaimer variant="full" />
    </div>
  );
}
