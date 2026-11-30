import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { fmtPct, fmtUnits } from "../format";

export interface Slice {
  id: string;
  label: string;
  value: number;
  color: string;
  note?: string;
}

/**
 * Donut with a 2px surface gap between slices, the total in the hole, and a legend of buttons
 * (name, count, share), so every slice is reachable by keyboard and never identified by colour alone.
 */
export function Donut({
  data,
  centerValue,
  centerLabel,
  onOpen,
  ariaLabel,
  size = 168,
}: {
  data: Slice[];
  centerValue: string;
  centerLabel: string;
  onOpen?: (s: Slice) => void;
  ariaLabel: string;
  size?: number;
}) {
  const total = data.reduce((a, s) => a + s.value, 0);
  return (
    <div className="donut">
      <div className="donut__plot" style={{ width: size, height: size }} role="img" aria-label={ariaLabel}>
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="label"
              innerRadius="64%"
              outerRadius="100%"
              startAngle={90}
              endAngle={-270}
              paddingAngle={data.filter((d) => d.value > 0).length > 1 ? 1.5 : 0}
              stroke="var(--card)"
              strokeWidth={2}
              isAnimationActive={false}
              onClick={(_, i) => onOpen?.(data[i])}
              style={{ cursor: onOpen ? "pointer" : undefined }}
            >
              {data.map((s) => (
                <Cell key={s.id} fill={s.color} />
              ))}
            </Pie>
            <Tooltip
              isAnimationActive={false}
              content={(p) => {
                const s = p.payload?.[0]?.payload as Slice | undefined;
                return p.active && s ? (
                  <div className="chart-tip">
                    <div className="chart-tip__date">{s.label}</div>
                    <div>
                      {fmtUnits(s.value)} items · {fmtPct(total ? s.value / total : 0)}
                    </div>
                  </div>
                ) : null;
              }}
            />
          </PieChart>
        </ResponsiveContainer>
        <div className="donut__center" aria-hidden="true">
          <span className="donut__value">{centerValue}</span>
          <span className="donut__label">{centerLabel}</span>
        </div>
      </div>
      <ul className="donut__legend">
        {data.map((s) => {
          const inner = (
            <>
              <span className="donut__swatch" style={{ background: s.color }} aria-hidden="true" />
              <span className="donut__name">
                {s.label}
                {s.note && <span className="donut__note">{s.note}</span>}
              </span>
              <span className="donut__count">{fmtUnits(s.value)}</span>
              <span className="donut__share">{fmtPct(total ? s.value / total : 0)}</span>
            </>
          );
          return (
            <li key={s.id}>
              {onOpen ? (
                <button type="button" className="donut__row" onClick={() => onOpen(s)} aria-label={`${s.label}: ${fmtUnits(s.value)} items. Open list`}>
                  {inner}
                </button>
              ) : (
                <div className="donut__row">{inner}</div>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
