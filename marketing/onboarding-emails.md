# Beta onboarding emails (5-sequence drafts)

**Drafts only — do not send.** Tone: calm, non-clinical, privacy-accurate.

Shared footer for every email:

```
MindMap is a self-tracking tool for wellness reflection. It is not medical advice
and does not diagnose, treat, cure, or prevent any condition.

If you are in crisis or thinking about harming yourself, help is available:
988 Suicide & Crisis Lifeline (US) — call or text 988 · https://988lifeline.org
```

Suggested from-name: MindMap  
Suggested UTM on links: `utm_source=email&utm_medium=onboarding&utm_campaign=beta_d{N}`

---

## Email 1 — Welcome (Day 0)

**Subject:** Welcome to the MindMap free beta  
**Preview:** A calm check-in under 90 seconds — whenever you’re ready.

Hi {{first_name|there}},

Thanks for joining the MindMap free beta.

There’s nothing you need to set up perfectly. When you have a quiet minute, open the app and try a single check-in — mood, sleep, energy, or whatever feels useful today.

Your journal entries are encrypted (AES-256-GCM). You can export or delete your data anytime.

Start here: https://getmindmapplus.app/today?utm_source=email&utm_medium=onboarding&utm_campaign=beta_d0

Glad you’re here,  
The MindMap team

---

## Email 2 — First check-in nudge (Day 1)

**Subject:** One calm check-in  
**Preview:** Under 90 seconds. No streak pressure from us.

Hi {{first_name|there}},

If you haven’t logged yet, today is a gentle place to begin.

A MindMap check-in is meant to be short: notice how you’re doing, save it, and move on. There’s no grade and no diagnosis — just a private record that belongs to you.

Log today’s check-in: https://getmindmapplus.app/today?utm_source=email&utm_medium=onboarding&utm_campaign=beta_d1

— MindMap

---

## Email 3 — Baseline story (Day 3)

**Subject:** Why we ask for 10 days  
**Preview:** A quiet baseline before personal insights unlock.

Hi {{first_name|there}},

MindMap waits for a 10-day baseline before unlocking personal pattern insights.

That pause is intentional. Short windows can look like “answers” when they’re only noise. A little history helps reflections stay grounded in *your* logs — still observations, never medical conclusions.

Keep going at your pace: https://getmindmapplus.app/home?utm_source=email&utm_medium=onboarding&utm_campaign=beta_d3

— MindMap

---

## Email 4 — Privacy reminder (Day 5)

**Subject:** Your data stays yours  
**Preview:** Encrypted journals. Export or delete anytime.

Hi {{first_name|there}},

A quick privacy reminder while you’re settling into the beta:

- Journal entries are encrypted with AES-256-GCM  
- You can export your history when you want a copy  
- You can delete your data and account when you’re done  

We built MindMap to stay quiet and private — not to turn your check-ins into ads.

Privacy & data controls: https://getmindmapplus.app/settings?utm_source=email&utm_medium=onboarding&utm_campaign=beta_d5  
(or https://getmindmapplus.app/data-deletion for deletion details)

— MindMap

---

## Email 5 — Patterns & invite (Day 10)

**Subject:** Your baseline window  
**Preview:** Reflect on your own signals — and invite a friend if it feels right.

Hi {{first_name|there}},

Around now, many beta testers reach the 10-day baseline window. If you’ve been checking in, you can explore personal patterns based only on what you logged.

Remember: MindMap highlights possible relationships in your data for reflection. It does not diagnose or predict illness.

If MindMap has felt useful, you can share a private beta link with a friend (it won’t include your journal or email): https://getmindmapplus.app/invite?utm_source=email&utm_medium=onboarding&utm_campaign=beta_d10

Thanks for helping us keep the experience calm.

— MindMap

---

## QA before any real send

- [ ] No medical advice language  
- [ ] AES-256-GCM / export / delete claims still accurate  
- [ ] 988 footer present on all five  
- [ ] Links resolve in production  
- [ ] Unsubscribe path works (product/ESP config)
