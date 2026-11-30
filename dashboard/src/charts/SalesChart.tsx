import { useMemo } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtCompact, fmtDay, fmtDayShort, fmtUnits } from "../format";

export interface SalesPoint {
  date: string;
  actual: number | null;
  expected: number | null;
  low: number | null;
  high: number | null;
  /** [low, high] for the shaded band. */
  range: [number, number] | null;
}

export function toSalesPoint(p: {
  date: string;
  actual?: number | null;
  q10?: number | null;
  q50?: number | null;
  q90?: number | null;
}): SalesPoint {
  const low = p.q10 ?? null;
  const high = p.q90 ?? null;
  return {
    date: p.date,
    actual: p.actual ?? null,
    expected: p.q50 ?? null,
    low,
    high,
    range: low != null && high != null ? [low, high] : null,
  };
}

export const TICK = { fill: "var(--muted)", fontSize: 11 };

function evenTicks(dates: string[], n: number): string[] {
  if (dates.length <= n) return dates;
  const step = (dates.length - 1) / (n - 1);
  return Array.from({ length: n }, (_, i) => dates[Math.round(i * step)]);
}

function TipBody({ p }: { p: SalesPoint }) {
  return (
    <div className="chart-tip">
      <div className="chart-tip__date">{fmtDay(p.date)}</div>
      {p.actual != null && (
        <div>
          <span className="key key--actual" aria-hidden="true" /> Sold {fmtUnits(p.actual)}
        </div>
      )}
      {p.expected != null && (
        <div>
          <span className="key key--expected" aria-hidden="true" /> Expected {fmtUnits(p.expected)}
        </div>
      )}
      {p.low != null && p.high != null && (
        <div>
          <span className="key key--band" aria-hidden="true" /> Likely range {fmtUnits(p.low)}–{fmtUnits(p.high)}
        </div>
      )}
    </div>
  );
}

export function SalesLegend() {
  return (
    <ul className="legend" aria-hidden="true">
      <li>
        <span className="key key--actual" /> Actual
      </li>
      <li>
        <span className="key key--expected" /> Expected
      </li>
      <li>
        <span className="key key--band" /> Likely range (8 in 10 days)
      </li>
    </ul>
  );
}

/** Actual sales, expected sales and the likely-range band, with a "today" marker. */
export function SalesChart({
  data,
  today,
  ariaLabel,
  height = 300,
}: {
  data: SalesPoint[];
  today: string | null;
  ariaLabel: string;
  height?: number;
}) {
  const ticks = useMemo(() => evenTicks(data.map((d) => d.date), 6), [data]);

  return (
    <div className="chart" role="img" aria-label={ariaLabel}>
      <SalesLegend />
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={data} margin={{ top: 18, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis
            dataKey="date"
            ticks={ticks}
            interval={0}
            tickFormatter={(d: string) => fmtDayShort(d)}
            tick={TICK}
            tickLine={false}
            axisLine={{ stroke: "var(--axis)" }}
            tickMargin={6}
          />
          <YAxis
            width={44}
            tickCount={4}
            allowDecimals={false}
            tickFormatter={(v: number) => fmtCompact(v)}
            tick={TICK}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip
            cursor={{ stroke: "var(--muted)", strokeWidth: 1 }}
            isAnimationActive={false}
            content={(props) => {
              const p = props.payload?.[0]?.payload as SalesPoint | undefined;
              return props.active && p ? <TipBody p={p} /> : null;
            }}
          />
          <Area
            type="monotone"
            dataKey="range"
            stroke="none"
            fill="var(--accent)"
            fillOpacity={0.14}
            isAnimationActive={false}
            activeDot={false}
          />
          {today && (
            <ReferenceLine
              x={today}
              stroke="var(--ink-2)"
              strokeDasharray="3 3"
              label={{ value: "Today", position: "top", fill: "var(--ink-2)", fontSize: 11 }}
            />
          )}
          <Line
            type="monotone"
            dataKey="actual"
            stroke="var(--c-actual)"
            strokeWidth={1.75}
            dot={false}
            activeDot={{ r: 4, stroke: "var(--card)", strokeWidth: 2 }}
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="expected"
            stroke="var(--accent)"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 4, stroke: "var(--card)", strokeWidth: 2 }}
            isAnimationActive={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
