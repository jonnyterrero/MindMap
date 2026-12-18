import type { Metadata } from "next";
import { createClient } from "@/lib/supabase-server";
import { ShareBetaCard } from "@/components/referral/share-beta-card";

export const metadata: Metadata = {
  title: "Share beta invite",
  robots: { index: false, follow: false },
};

/**
 * Dedicated invite route — keeps referral UI out of home/recap/retention.
 * Auth is enforced by the (app) layout.
 */
export default async function InvitePage() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  let referralCode: string | null = null;
  let referralCount = 0;

  if (user) {
    const { data } = await supabase
      .from("profiles")
      .select("referral_code, referral_count")
      .eq("id", user.id)
      .maybeSingle();
    referralCode =
      typeof data?.referral_code === "string" ? data.referral_code : null;
    referralCount =
      typeof data?.referral_count === "number" ? data.referral_count : 0;
  }

  const origin =
    (process.env.NEXT_PUBLIC_APP_URL ?? "https://getmindmapplus.app").replace(
      /\/$/,
      "",
    ) || "https://getmindmapplus.app";

  return (
    <div className="mx-auto max-w-lg space-y-6 px-1 py-2">
      <div className="space-y-2">
        <h1 className="text-2xl font-bold tracking-tight font-[family-name:var(--font-space-grotesk)]">
          Invite a friend
        </h1>
        <p className="text-sm text-muted-foreground">
          Share a calm link to the MindMap free beta. Your personal data stays
          private.
        </p>
      </div>
      <ShareBetaCard
        referralCode={referralCode}
        referralCount={referralCount}
        origin={origin}
      />
    </div>
  );
}
