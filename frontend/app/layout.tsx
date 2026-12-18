import type React from "react"
import type { Metadata, Viewport } from "next"
import { Space_Grotesk, DM_Sans } from "next/font/google"
import "./globals.css"
import { UpdatePrompt } from "@/components/update-prompt"
import { PrivacyAwareTelemetry } from "@/components/privacy-aware-telemetry"
import { THEME_INIT_SCRIPT } from "@/lib/themes"

const spaceGrotesk = Space_Grotesk({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-space-grotesk",
})

const dmSans = DM_Sans({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-dm-sans",
})

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  // No maximumScale/userScalable clamp: pinning the scale to 1 blocks pinch-zoom,
  // which fails WCAG 1.4.4 and is hostile to low-vision users on a health app.
  viewportFit: "cover",
  themeColor: "#8955bd",
}

export const metadata: Metadata = {
  metadataBase: new URL("https://getmindmapplus.app"),
  title: {
    default:
      "MindMap — Calm 90-Second Daily Check-Ins & Personal Pattern Insights",
    template: "%s | MindMap",
  },
  description:
    "A calm daily check-in under 90 seconds. Spot your own patterns in mood, sleep, energy, and routines. Self-tracking for wellness reflection — not medical advice.",
  manifest: "/manifest.json",
  openGraph: {
    type: "website",
    url: "https://getmindmapplus.app",
    siteName: "MindMap",
    title:
      "MindMap — Calm 90-Second Daily Check-Ins & Personal Pattern Insights",
    description:
      "Private self-tracking for mood, sleep, energy, and daily patterns. Not medical advice — just your own signals, organized.",
  },
  twitter: {
    card: "summary",
    title:
      "MindMap — Calm 90-Second Daily Check-Ins & Personal Pattern Insights",
    description:
      "A calm daily check-in under 90 seconds. Spot your own patterns — self-tracking, not medical advice.",
  },
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    // `data-app-theme` is set below, before first paint, from the theme cookie.
    // suppressHydrationWarning: the server cannot know the attribute the script
    // is about to write, and that mismatch on <html> alone is expected.
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className={`font-sans ${spaceGrotesk.variable} ${dmSans.variable} antialiased`}>
        {children}
        <PrivacyAwareTelemetry />
        <UpdatePrompt />
      </body>
    </html>
  )
}
