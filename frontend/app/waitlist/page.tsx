import { isInviteGateEnabled } from "@/lib/invite-gate-flag";
import { WaitlistForm } from "./waitlist-form";

export default function WaitlistPage() {
  const inviteGateEnabled = isInviteGateEnabled();
  return <WaitlistForm inviteGateEnabled={inviteGateEnabled} />;
}
