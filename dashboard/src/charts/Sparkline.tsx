import { fmtUnits } from "../format";

/**
 * KPI sparkline: weekly values, the actual part in the de-emphasis ink and the expected part in the
 * accent, with an end dot. `split` is the index of the first expected value (values.length = all actual).
 */
export function Sparkline({
  values,
  split,
  width = 120,
  height = 32,
  label,
}: {
  values: number[];
  split?: number;
  width?: number;
  height?: number;
  label: string;
}) {
  const v = values.filter((x) => Number.isFinite(x));
  if (v.length < 2) return null;
  const pad = 3;
  const max = Math.max(...v);
  const min = Math.min(0, ...v);
  const span = max - min || 1;
  const x = (i: number) => pad + (i * (width - 2 * pad)) / (v.length - 1);
  const y = (n: number) => height - pad - ((n - min) * (height - 2 * pad)) / span;
  const s = split ?? v.length;
  const path = (from: number, to: number) =>
    v
      .slice(from, to + 1)
      .map((n, i) => `${i === 0 ? "M" : "L"}${x(from + i).toFixed(1)},${y(n).toFixed(1)}`)
      .join(" ");
  const last = v.length - 1;
  const area = `${path(0, Math.min(s - 1, last))} L${x(Math.min(s - 1, last)).toFixed(1)},${height - pad} L${x(0).toFixed(1)},${height - pad} Z`;

  return (
    <svg className="spark" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
      <path d={area} fill="var(--c-actual)" opacity={0.08} />
      <path d={path(0, Math.min(s - 1, last))} fill="none" stroke="var(--c-actual)" strokeWidth={1.5} strokeLinejoin="round" />
      {s <= last && (
        <path
          d={path(Math.max(0, s - 1), last)}
          fill="none"
          stroke="var(--accent)"
          strokeWidth={2}
          strokeDasharray="3 2"
          strokeLinejoin="round"
        />
      )}
      <circle cx={x(last)} cy={y(v[last])} r={3} fill={s <= last ? "var(--accent)" : "var(--c-actual)"} stroke="var(--card)" strokeWidth={1.5} />
    </svg>
  );
}

/** Tiny weekly-sales line for table rows. */
export function MiniTrend({ values }: { values: number[] | null | undefined }) {
  const v = (values ?? []).filter((n) => Number.isFinite(n));
  if (v.length < 2) return <span className="muted">—</span>;
  return (
    <Sparkline
      values={v}
      width={64}
      height={18}
      label={`Weekly sales, last ${v.length} weeks: ${v.map((n) => fmtUnits(n)).join(", ")}`}
    />
  );
}
