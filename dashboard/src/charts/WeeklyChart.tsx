import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { WeekPoint } from "../analytics";
import { fmtCompact, fmtDate, fmtUnits } from "../format";
import { TICK } from "./SalesChart";

/** Weekly units: 8 weeks sold (slate) and 4 weeks expected (accent), one baseline, legend above. */
export function WeeklyChart({ data, ariaLabel, height = 240 }: { data: WeekPoint[]; ariaLabel: string; height?: number }) {
  return (
    <div className="chart" role="img" aria-label={ariaLabel}>
      <ul className="legend" aria-hidden="true">
        <li>
          <span className="key key--actual-box" /> Sold per week
        </li>
        <li>
          <span className="key key--expected-box" /> Expected per week (4-week average)
        </li>
      </ul>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap="22%">
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="label" tick={TICK} tickLine={false} axisLine={{ stroke: "var(--axis)" }} interval="preserveStartEnd" />
          <YAxis width={44} tickCount={4} tickFormatter={(v: number) => fmtCompact(v)} tick={TICK} tickLine={false} axisLine={false} />
          <Tooltip
            cursor={{ fill: "var(--hover)" }}
            isAnimationActive={false}
            content={(p) => {
              const w = p.payload?.[0]?.payload as WeekPoint | undefined;
              return p.active && w ? (
                <div className="chart-tip">
                  <div className="chart-tip__date">{w.end ? `Week to ${fmtDate(w.end)}` : w.label}</div>
                  <div>
                    {w.kind === "actual" ? "Sold" : "Expected"} {fmtUnits(w.units)}
                  </div>
                </div>
              ) : null;
            }}
          />
          <Bar dataKey="units" radius={[4, 4, 0, 0]} maxBarSize={24} isAnimationActive={false}>
            {data.map((w, i) => (
              <Cell key={i} fill={w.kind === "actual" ? "var(--c-actual)" : "var(--accent)"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
