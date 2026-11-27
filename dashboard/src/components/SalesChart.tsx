import { useMemo } from "react";
import { Area, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmtDay, fmtDayShort, fmtUnits } from "../format";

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

const TICK = { fill: "var(--muted)", fontSize: 12, fontFamily: "var(--mono)" };

function evenTicks(dates: string[], n: number): string[] {
  if (dates.length <= n) return dates;
  const step = (dates.length - 1) / (n - 1);
  return Array.from({ length: n }, (_, i) => dates[Math.round(i * step)]);
}

interface LabelProps {
  x?: number | string;
  y?: number | string;
  index?: number;
}

/** Recharts label renderer that writes `text` next to one data point only. */
function endLabel(text: string, at: number, anchor: "start" | "end", dy: number, fill: string) {
  // eslint-disable-next-line react/display-name
  return (props: LabelProps) => {
    if (props.index !== at || props.x == null || props.y == null) return <g />;
    const x = Number(props.x) + (anchor === "start" ? 6 : -6);
    return (
      <text x={x} y={Number(props.y) + dy} textAnchor={anchor} fill={fill} fontSize={12} fontWeight={600}>
        {text}
      </text>
    );
  };
}

function TipBody({ p }: { p: SalesPoint }) {
  return (
    <div className="chart-tip">
      <div className="chart-tip__date">{fmtDay(p.date)}</div>
      {p.actual != null && <div>Sold {fmtUnits(p.actual)}</div>}
      {p.expected != null && <div>Expected {fmtUnits(p.expected)}</div>}
      {p.low != null && p.high != null && (
        <div>
          Range {fmtUnits(p.low)}–{fmtUnits(p.high)}
        </div>
      )}
    </div>
  );
}

/** Actual sales, expected sales and a muted range band, labelled directly at the line ends. */
export function SalesChart({
  data,
  today,
  ariaLabel,
  height = 340,
}: {
  data: SalesPoint[];
  today: string | null;
  ariaLabel: string;
  height?: number;
}) {
  const ticks = useMemo(() => evenTicks(data.map((d) => d.date), 5), [data]);
  const lastActual = useMemo(() => {
    for (let i = data.length - 1; i >= 0; i--) if (data[i].actual != null) return i;
    return -1;
  }, [data]);
  const lastForecast = useMemo(() => {
    for (let i = data.length - 1; i >= 0; i--) if (data[i].expected != null) return i;
    return -1;
  }, [data]);
  const hasForecast = lastForecast >= 0;

  return (
    <div className="chart" role="img" aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={data} margin={{ top: 22, right: hasForecast ? 64 : 12, bottom: 0, left: 0 }}>
          <XAxis
            dataKey="date"
            ticks={ticks}
            interval={0}
            tickFormatter={(d: string) => fmtDayShort(d)}
            tick={TICK}
            tickLine={false}
            axisLine={{ stroke: "var(--rule)" }}
            tickMargin={6}
          />
          <YAxis
            width={40}
            tickCount={3}
            allowDecimals={false}
            tickFormatter={(v: number) => fmtUnits(v)}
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
            fillOpacity={0.13}
            isAnimationActive={false}
            activeDot={false}
          />
          {/* invisible line along the top of the band, only to carry its label */}
          {hasForecast && (
            <Line
              dataKey="high"
              stroke="none"
              dot={false}
              activeDot={false}
              isAnimationActive={false}
              label={endLabel("range", lastForecast, "start", -2, "var(--muted)")}
            />
          )}
          {today && (
            <ReferenceLine
              x={today}
              stroke="var(--ink)"
              strokeWidth={1}
              label={{ value: "today", position: "top", fill: "var(--ink)", fontSize: 11 }}
            />
          )}
          <Line
            type="monotone"
            dataKey="actual"
            stroke="var(--ink)"
            strokeWidth={1.5}
            dot={false}
            activeDot={{ r: 3 }}
            isAnimationActive={false}
            label={endLabel("actual", lastActual, "end", -10, "var(--ink)")}
          />
          <Line
            type="monotone"
            dataKey="expected"
            stroke="var(--accent)"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 3 }}
            isAnimationActive={false}
            label={endLabel("expected", lastForecast, "start", 10, "var(--accent)")}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
