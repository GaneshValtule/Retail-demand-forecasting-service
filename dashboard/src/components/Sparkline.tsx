import { fmtUnits } from "../format";

const W = 64;
const H = 18;
const PAD = 2;
/** Last 4 weeks vs the 4 before: a change this large counts as a trend. */
const TREND = 0.25;

export type Trend = "up" | "down" | "flat";

export function trendOf(values: number[]): Trend {
  if (values.length < 8) return "flat";
  const prev = values.slice(-8, -4).reduce((a, v) => a + v, 0);
  const last = values.slice(-4).reduce((a, v) => a + v, 0);
  if (prev === 0) return last > 0 ? "up" : "flat";
  const change = last / prev - 1;
  return change >= TREND ? "up" : change <= -TREND ? "down" : "flat";
}

/** Tiny weekly-sales line: ink stroke, dot on the latest week, accent only when the trend moved ≥25%. */
export function Sparkline({ values }: { values: number[] | null | undefined }) {
  const v = (values ?? []).filter((x) => Number.isFinite(x));
  if (v.length < 2) return <span className="spark spark--empty" aria-label="No weekly sales yet">—</span>;

  const max = Math.max(...v);
  const min = Math.min(...v);
  const span = max - min || 1;
  const x = (i: number) => PAD + (i * (W - 2 * PAD)) / (v.length - 1);
  // Flat series sit mid-height rather than on the floor.
  const y = (n: number) => (max === min ? H / 2 : H - PAD - ((n - min) * (H - 2 * PAD)) / span);
  const d = v.map((n, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(n).toFixed(1)}`).join(" ");
  const trend = trendOf(v);
  const last = v.length - 1;

  return (
    <svg
      className={`spark${trend === "flat" ? "" : " spark--moved"}`}
      width={W}
      height={H}
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Weekly sales last ${v.length} weeks: ${v.map((n) => fmtUnits(n)).join(", ")}; trend ${trend}`}
    >
      <path d={d} fill="none" stroke="currentColor" strokeWidth={1.25} strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={x(last)} cy={y(v[last])} r={1.8} fill="currentColor" />
    </svg>
  );
}
