import { isInviteGateEnabled } from "@/lib/invite-gate-flag";
import { SignUpForm } from "./signup-form";

export default function SignUpPage() {
  const inviteGateEnabled = isInviteGateEnabled();
  return <SignUpForm inviteGateEnabled={inviteGateEnabled} />;
}
