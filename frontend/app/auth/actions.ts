"use server";

import { revalidatePath } from "next/cache";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase-server";

export async function signout() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (user) {
    await supabase
      .from("device_push_tokens")
      .update({ is_active: false })
      .eq("user_id", user.id)
      .eq("is_active", true);
  }
  await supabase.auth.signOut();
  revalidatePath("/", "layout");
  redirect("/login");
}
