import React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import traceData from "./remotion_trace.json";

type TracePoint = {
  t: number;
  raw: number;
  vanilla: number;
  adaptive: number;
  nis: number;
  q_scale: number;
  kept: boolean;
};

type SurpriseWindow = {
  t_start: number;
  t_end: number;
  t_peak: number;
  peak_nis: number;
  duration_points: number;
};

const BG = "#0A0A0A";
const MUTED = "#334155";
const AMBER = "#f59e0b";
const GREEN = "#00ff41";
const TEXT = "#e2e8f0";

/**
 * Minimal 3Blue1Brown-style Remotion scene illustrating Innovation-Gated Token Compression:
 *   Beat 1 (0–3s) : Raw noisy stream + Vanilla (#f59e0b) vs. Adaptive (#00ff41) draw-in
 *   Beat 2 (3–6s) : NIS threshold sweep dims dropped points (#334155) & flares kept surprises (#00ff41)
 *   Beat 3 (6–10s): Collapse into proportional Raw vs. Compressed bar + drift-safe packet readout
 */
export const RemotionCompressionScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();

  const points: TracePoint[] = traceData.points;
  const windows: SurpriseWindow[] = traceData.windows;
  const meta = traceData.meta;

  const beat1End = 3 * fps;
  const beat2End = 6 * fps;

  // Beat 1: progressive reveal of time-series points
  const drawProgress = interpolate(frame, [0, beat1End], [0, 1], { extrapolateRight: "clamp" });
  const visibleCount = Math.max(2, Math.floor(drawProgress * points.length));

  // Beat 2: NIS threshold sweep from left -> right across t
  const sweepProgress = interpolate(frame, [beat1End, beat2End], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  // Beat 3: collapse readout & payload mass ratio bar entrance
  const collapseSpring = spring({
    frame: Math.max(0, frame - beat2End),
    fps,
    config: { damping: 16, stiffness: 120 },
  });

  const padX = 96;
  const plotW = width - padX * 2;
  const plotTop = 160;
  const plotH = 440;

  const minT = points[0]?.t ?? 0;
  const maxT = points[points.length - 1]?.t ?? 1;
  const allVals = points.flatMap((p) => [p.raw, p.vanilla, p.adaptive]);
  const minY = Math.min(...allVals) - 2;
  const maxY = Math.max(...allVals) + 2;

  const mapX = (t: number) => padX + ((t - minT) / Math.max(1e-6, maxT - minT)) * plotW;
  const mapY = (v: number) => plotTop + plotH - ((v - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const sweepX = padX + sweepProgress * plotW;
  const visiblePoints = points.slice(0, visibleCount);

  const vanillaPath = visiblePoints
    .map((p, i) => `${i === 0 ? "M" : "L"}${mapX(p.t).toFixed(1)},${mapY(p.vanilla).toFixed(1)}`)
    .join(" ");
  const adaptivePath = visiblePoints
    .map((p, i) => `${i === 0 ? "M" : "L"}${mapX(p.t).toFixed(1)},${mapY(p.adaptive).toFixed(1)}`)
    .join(" ");

  const compressedRatio =
    meta.raw_tokens_est > 0 ? Math.max(0.03, meta.compressed_tokens_est / meta.raw_tokens_est) : 0.1;

  const phaseLabel =
    frame < beat1End
      ? "01 // RAW TELEMETRY STREAM"
      : frame < beat2End
        ? `02 // NIS GATE SWEEP (χ² > ${meta.nis_threshold})`
        : `03 // COMPRESSED LLM PACKET (${meta.tokens_saved_pct}% SAVED)`;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: BG,
        color: TEXT,
        fontFamily: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
        padding: 48,
      }}
    >
      {/* Top Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", padding: "0 48px" }}>
        <div>
          <div style={{ fontSize: 18, color: GREEN, letterSpacing: 2 }}>{phaseLabel}</div>
          <div style={{ fontSize: 34, fontWeight: 700, marginTop: 6 }}>
            NIS-Adaptive Kalman Token Compression
          </div>
        </div>
        <div style={{ fontSize: 18, color: "#94a3b8" }}>
          RMSE: <span style={{ color: AMBER }}>{meta.vanilla_rmse}</span> →{" "}
          <span style={{ color: GREEN }}>{meta.adaptive_rmse}</span> ({meta.rmse_improvement_pct}% better)
        </div>
      </div>

      {/* Main Signal + NIS Sweep Plot */}
      <svg width={width} height={plotTop + plotH + 40} style={{ position: "absolute", top: 0, left: 0 }}>
        {/* Muted baseline grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const y = plotTop + frac * plotH;
          return <line key={frac} x1={padX} y1={y} x2={padX + plotW} y2={y} stroke="#1e293b" strokeWidth={1} />;
        })}

        {/* Vanilla KF (amber) & NIS-Adaptive KF (terminal green) */}
        <path d={vanillaPath} fill="none" stroke={AMBER} strokeWidth={2.5} opacity={0.85} />
        <path d={adaptivePath} fill="none" stroke={GREEN} strokeWidth={3} />

        {/* Raw points: dimmed (#334155) once swept past if dropped; flared (#00ff41) if kept */}
        {visiblePoints.map((p) => {
          const cx = mapX(p.t);
          const cy = mapY(p.raw);
          const swept = frame >= beat1End && cx <= sweepX;
          const fill = swept ? (p.kept ? GREEN : MUTED) : "#64748b";
          const radius = swept && p.kept ? 6 : 3;
          const opacity = swept ? (p.kept ? 1 : 0.28) : 0.65;
          return <circle key={p.t} cx={cx} cy={cy} r={radius} fill={fill} opacity={opacity} />;
        })}

        {/* Active NIS sweep scanline during Beat 2 */}
        {frame >= beat1End && frame < beat2End && (
          <line x1={sweepX} y1={plotTop} x2={sweepX} y2={plotTop + plotH} stroke={GREEN} strokeWidth={2} strokeDasharray="6 4" />
        )}
      </svg>

      {/* Beat 3: Proportional Payload Mass Ratio Bar + Compressed Packet Readout */}
      <div
        style={{
          position: "absolute",
          left: padX,
          right: padX,
          bottom: 56,
          opacity: collapseSpring,
          transform: `translateY(${(1 - collapseSpring) * 28}px)`,
          border: `1px solid ${MUTED}`,
          borderRadius: 10,
          padding: 24,
          backgroundColor: "#111318",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 14, fontSize: 18 }}>
          <span>PAYLOAD MASS RATIO</span>
          <span style={{ color: GREEN }}>
            net_drift: {meta.net_drift >= 0 ? "+" : ""}
            {meta.net_drift} · {windows.length} debounced windows · {meta.tokens_saved_pct}% tokens saved
          </span>
        </div>

        {/* Raw Stream Bar (full width #334155) */}
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 14, color: "#94a3b8", marginBottom: 4 }}>
            Raw Stream — {meta.raw_tokens_est.toLocaleString()} tokens
          </div>
          <div style={{ width: "100%", height: 22, backgroundColor: MUTED, borderRadius: 4 }} />
        </div>

        {/* Compressed Packet Bar (proportional #00ff41) */}
        <div style={{ marginBottom: 16 }}>
          <div style={{ fontSize: 14, color: GREEN, marginBottom: 4 }}>
            Compressed Packet — {meta.compressed_tokens_est.toLocaleString()} tokens ({meta.tokens_saved_pct}% saved)
          </div>
          <div style={{ width: "100%", height: 22, backgroundColor: "#1e293b", borderRadius: 4, overflow: "hidden" }}>
            <div
              style={{
                width: `${(compressedRatio * 100 * collapseSpring).toFixed(2)}%`,
                height: "100%",
                backgroundColor: GREEN,
                borderRadius: 4,
              }}
            />
          </div>
        </div>

        {/* Debounced Surprise Windows Strip */}
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 14 }}>
          {windows.map((w, idx) => (
            <div
              key={`${w.t_peak}-${idx}`}
              style={{
                border: `1px solid ${GREEN}`,
                borderRadius: 6,
                padding: "6px 10px",
                color: TEXT,
              }}
            >
              t={w.t_start}–{w.t_end} (peak {w.t_peak}, {w.duration_points} pts) ·{" "}
              <span style={{ color: GREEN }}>NIS {w.peak_nis}</span>
            </div>
          ))}
        </div>
      </div>
    </AbsoluteFill>
  );
};
