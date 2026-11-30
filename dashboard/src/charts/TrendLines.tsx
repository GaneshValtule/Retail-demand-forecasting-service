import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmtDate, fmtDayShort, fmtPct } from "../format";
import { TICK } from "./SalesChart";

export interface TrendSeries {
  key: string;
  label: string;
  color: string;
}

/** Percentages over time on one axis (e.g. error 7-day vs 28-day), legend above, optional target line. */
export function TrendLines<T extends { date: string }>({
  data,
  series,
  ariaLabel,
  height = 200,
  target,
  targetLabel,
  domain,
}: {
  data: T[];
  series: TrendSeries[];
  ariaLabel: string;
  height?: number;
  target?: number;
  targetLabel?: string;
  domain?: [number, number];
}) {
  const few = data.length < 3;
  return (
    <div className="chart" role="img" aria-label={ariaLabel}>
      <ul className="legend" aria-hidden="true">
        {series.map((s) => (
          <li key={s.key}>
            <span className="key key--line" style={{ background: s.color }} /> {s.label}
          </li>
        ))}
        {target != null && (
          <li>
            <span className="key key--target" /> {targetLabel ?? "Target"}
          </li>
        )}
      </ul>
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="date" tickFormatter={fmtDayShort} minTickGap={36} tick={TICK} tickLine={false} axisLine={{ stroke: "var(--axis)" }} />
          <YAxis
            width={44}
            tickCount={4}
            domain={domain ?? ["auto", "auto"]}
            tickFormatter={(v: number) => fmtPct(v)}
            tick={TICK}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip
            isAnimationActive={false}
            content={(p) =>
              p.active && p.payload?.length ? (
                <div className="chart-tip">
                  <div className="chart-tip__date">{fmtDate(String(p.label))}</div>
                  {series.map((s) => {
                    const v = (p.payload?.[0]?.payload as Record<string, number | null>)?.[s.key];
                    return (
                      <div key={s.key}>
                        <span className="key key--line" style={{ background: s.color }} aria-hidden="true" /> {s.label}{" "}
                        {fmtPct(v, 1)}
                      </div>
                    );
                  })}
                </div>
              ) : null
            }
          />
          {target != null && <ReferenceLine y={target} stroke="var(--ink-2)" strokeDasharray="4 3" />}
          {series.map((s) => (
            <Line
              key={s.key}
              dataKey={s.key}
              name={s.label}
              stroke={s.color}
              strokeWidth={2}
              dot={few ? { r: 4, fill: s.color, stroke: "var(--card)", strokeWidth: 2 } : false}
              activeDot={{ r: 4, stroke: "var(--card)", strokeWidth: 2 }}
              isAnimationActive={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
