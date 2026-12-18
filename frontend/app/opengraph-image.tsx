import { ImageResponse } from "next/og";

export const alt =
  "MindMap — Calm daily check-ins and personal pattern insights";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

/**
 * Calm wellness Open Graph card — soft gradients, no clinical/medical claims.
 */
export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: "64px 72px",
          background:
            "linear-gradient(145deg, #f7f2fb 0%, #efe8f8 42%, #e4eef8 100%)",
          fontFamily: "Georgia, 'Times New Roman', serif",
        }}
      >
        <div
          style={{
            position: "absolute",
            top: "-80px",
            right: "-40px",
            width: "420px",
            height: "420px",
            borderRadius: "9999px",
            background:
              "radial-gradient(circle, rgba(137,85,189,0.22) 0%, rgba(137,85,189,0) 70%)",
          }}
        />
        <div
          style={{
            position: "absolute",
            bottom: "-60px",
            left: "-20px",
            width: "360px",
            height: "360px",
            borderRadius: "9999px",
            background:
              "radial-gradient(circle, rgba(125,170,210,0.2) 0%, rgba(125,170,210,0) 70%)",
          }}
        />

        <div style={{ display: "flex", alignItems: "center", gap: "16px" }}>
          <div
            style={{
              width: "56px",
              height: "56px",
              borderRadius: "16px",
              background: "rgba(137,85,189,0.18)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "#6b3d96",
              fontSize: "28px",
              fontWeight: 700,
            }}
          >
            M
          </div>
          <div
            style={{
              fontSize: "36px",
              fontWeight: 700,
              letterSpacing: "-0.02em",
              color: "#2f2438",
            }}
          >
            MindMap
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
          <div
            style={{
              fontSize: "52px",
              lineHeight: 1.15,
              fontWeight: 700,
              letterSpacing: "-0.03em",
              color: "#2f2438",
              maxWidth: "900px",
            }}
          >
            A calm check-in under 90 seconds.
          </div>
          <div
            style={{
              fontSize: "26px",
              lineHeight: 1.4,
              color: "#5c5266",
              maxWidth: "820px",
            }}
          >
            Spot your own patterns in mood, sleep, energy, and routines —
            private self-tracking, not medical advice.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "12px",
            fontSize: "20px",
            color: "#6b3d96",
          }}
        >
          <div
            style={{
              padding: "10px 18px",
              borderRadius: "9999px",
              background: "rgba(255,255,255,0.7)",
              border: "1px solid rgba(137,85,189,0.25)",
            }}
          >
            getmindmapplus.app
          </div>
          <div style={{ color: "#7a7185" }}>
            Journal encrypted · Export or delete anytime
          </div>
        </div>
      </div>
    ),
    { ...size },
  );
}
