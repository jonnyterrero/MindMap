import { type EmailOtpType } from "@supabase/supabase-js";
import { type NextRequest, NextResponse } from "next/server";
import { createClient } from "@/lib/supabase-server";

// Supabase redirects here after a user clicks an email link — signup
// confirmation OR password recovery. Two link formats must BOTH work:
//   - token_hash + type → verifyOtp (our customized templates; stateless,
//     works across devices). Signup uses this today.
//   - code → exchangeCodeForSession (PKCE; what @supabase/ssr produces when
//     the email template is the Supabase default). Password-reset links were
//     arriving here with `code`, hitting the old token_hash-only path, and
//     bouncing every reset to /login?error=invalid_confirmation_link.
export async function GET(request: NextRequest) {
  const { searchParams, origin } = new URL(request.url);

  const token_hash = searchParams.get("token_hash");
  const type = searchParams.get("type") as EmailOtpType | null;
  const code = searchParams.get("code");

  // Only ever redirect to an internal path — never an attacker-supplied
  // absolute/protocol-relative URL passed via ?next=.
  const nextParam = searchParams.get("next") ?? "/home";
  const next =
    nextParam.startsWith("/") && !nextParam.startsWith("//") ? nextParam : "/home";

  const supabase = await createClient();

  // OTP (token_hash) flow — signup confirmations and token_hash-style
  // recovery templates.
  if (token_hash && type) {
    const { error } = await supabase.auth.verifyOtp({ type, token_hash });
    if (error) {
      console.error("[auth/confirm] OTP verification failed:", error.message);
      return NextResponse.redirect(
        `${origin}/login?error=${encodeURIComponent(error.message)}`
      );
    }
    return NextResponse.redirect(`${origin}${next}`);
  }

  // PKCE (code) flow — default Supabase email links, including password
  // reset. Mirrors /auth/callback.
  if (code) {
    const { error } = await supabase.auth.exchangeCodeForSession(code);
    if (error) {
      console.error("[auth/confirm] code exchange failed:", error.message);
      return NextResponse.redirect(
        `${origin}/login?error=${encodeURIComponent(error.message)}`
      );
    }
    return NextResponse.redirect(`${origin}${next}`);
  }

  // Neither credential present — malformed or already-consumed link.
  return NextResponse.redirect(`${origin}/login?error=invalid_confirmation_link`);
}
