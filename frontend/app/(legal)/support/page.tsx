import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Support · MindMap",
  description:
    "How to reach the MindMap support team during private beta, and where to get crisis help.",
};

export default function SupportPage() {
  return (
    <>
      <h1>Support</h1>
      <p>
        We&apos;re a small team and we read everything. Pick whichever channel
        fits — and if you need urgent help, use the crisis resources below
        first.
      </p>

      <h2>Email (private beta)</h2>
      <p>
        General help:{" "}
        <a href="mailto:support@heartwire.com">support@heartwire.com</a>
        <br />
        Privacy and data:{" "}
        <a href="mailto:privacy@heartwire.com">privacy@heartwire.com</a>
      </p>
      <p>
        <strong>Beta response SLA:</strong> we aim to reply within{" "}
        <strong>48 hours</strong> on business days during the private beta.
        These inboxes are for product, account, privacy, and data questions —
        they are <strong>not monitored for emergencies</strong> and are not a
        crisis line.
      </p>

      <aside
        role="note"
        aria-label="Crisis notice"
        className="not-prose my-6 rounded-lg border border-amber-300/50 bg-amber-50/60 p-4 text-sm text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/30 dark:text-amber-100"
      >
        <p className="font-semibold">
          If you are in crisis or immediate danger, do not email support.
        </p>
        <p className="mt-1 leading-relaxed">
          Contact emergency services or a crisis line now. In the United States,
          call or text <strong>988</strong>. See{" "}
          <a href="/crisis-resources" className="underline underline-offset-2">
            Crisis Resources
          </a>{" "}
          for more options.
        </p>
      </aside>

      <h2>Crisis resources</h2>
      <p>
        MindMap is a private self-tracking tool. It does not diagnose, treat, or
        provide emergency care, and support email is not a substitute for
        professional help.
      </p>
      <ul>
        <li>
          United States — call or text <strong>988</strong> for the Suicide
          &amp; Crisis Lifeline (24/7).
        </li>
        <li>
          United States — text <strong>HOME</strong> to <strong>741741</strong>{" "}
          for the Crisis Text Line.
        </li>
        <li>
          Worldwide —{" "}
          <a
            href="https://findahelpline.com"
            target="_blank"
            rel="noreferrer"
          >
            findahelpline.com
          </a>
          .
        </li>
        <li>
          Or call your local emergency number (911, 999, 112, 000, etc.).
        </li>
      </ul>

      <h2>Frequently asked</h2>
      <h3>How do I export my data?</h3>
      <p>
        Sign in, open{" "}
        <a href="/settings">Settings → Export Data</a>, choose a format,
        and we&apos;ll email you a private download link.
      </p>

      <h3>How do I delete my data?</h3>
      <p>
        See <a href="/data-deletion">Data Deletion</a>.
      </p>

      <h3>Does MindMap diagnose conditions?</h3>
      <p>
        No. See <a href="/medical-disclaimer">Medical Disclaimer</a>. MindMap
        never offers medical advice or diagnosis.
      </p>
    </>
  );
}
