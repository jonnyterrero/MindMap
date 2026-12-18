"use client";

import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";
import {
  AnalyticsEvent,
  attributionFlagsFromSnapshot,
  landingCtaClickedProps,
} from "@/lib/analytics-events";
import { captureEvent } from "@/lib/analytics";
import { readStoredAttribution } from "@/lib/attribution";

type CtaKind = "primary" | "secondary" | "nav" | "closing" | "preview";

type Props = Omit<ComponentProps<typeof Link>, "href" | "onClick"> & {
  href: "/signup" | "/waitlist" | (string & {});
  cta: CtaKind;
  children: ReactNode;
};

/**
 * Link wrapper that fires a privacy-safe landing_cta_clicked event.
 * Props include only anonymous attribution flags — never emails or health data.
 */
export function TrackCtaLink({ href, cta, children, ...rest }: Props) {
  return (
    <Link
      href={href}
      {...rest}
      onClick={() => {
        const snap = readStoredAttribution();
        captureEvent(
          AnalyticsEvent.LandingCtaClicked,
          landingCtaClickedProps({
            cta,
            href,
            attribution: attributionFlagsFromSnapshot(snap),
          }),
        );
      }}
    >
      {children}
    </Link>
  );
}
