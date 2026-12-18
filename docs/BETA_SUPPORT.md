# Private beta support path (M1.7)

**Audience:** beta testers and operators during the ~25–40 person private beta.  
**Product rule:** MindMap never diagnoses, treats, or gives medical advice. Support email is not a crisis service.

---

## Channels

| Channel | Address | Use for |
|---------|---------|---------|
| General product / account | `support@heartwire.com` | Bugs, invite/access, how-to, check-in or baseline questions |
| Privacy / data | `privacy@heartwire.com` | Export, deletion, privacy settings, data questions |
| In-app | [`/support`](../frontend/app/(legal)/support/page.tsx) | Same copy + crisis banner for testers |
| Crisis (not us) | 988 / 741741 / local emergency / [findahelpline.com](https://findahelpline.com) | Immediate danger or mental-health crisis |

---

## Response SLA (beta)

- **Target:** reply within **48 hours** on business days during private beta.
- **Scope:** product, account, privacy, and data questions only.
- **Not monitored for emergencies.** Do not use these inboxes for crisis contact. The `/support` page states this prominently and points to 988 and `/crisis-resources`.

If volume grows past private beta, revisit staffing before public launch (see `SHIP_PLAN.md` M3).

---

## Crisis copy checklist (human review)

Confirm once per beta cohort that:

1. `/support` and `/crisis-resources` both say MindMap is **not** an emergency service.
2. US numbers **988**, **741741** (text HOME), and **911** are present and accurate.
3. International pointer to findahelpline.com remains.
4. No diagnosis / medical-advice claims appear on either page.
5. Support email SLA copy still says **not monitored for emergencies**.

Keyword crisis detection in the app may surface the same resources; that is a safety shortcut, not clinical monitoring.

---

## Operator notes

- Prefer answering from the Heartwire addresses above so testers see a consistent from-line.
- Never ask testers to paste journal text, mood notes, medication names, or other PHI into Slack/email threads that feed analytics.
- Retention / activation metrics live in PostHog (opt-in) and SQL views from migration `035_beta_analytics_views.sql` (service_role only) — see `SHIP_PLAN.md` M1.6.
