import type { ReactNode } from "react";

export interface BarDatum {
  id: string;
  label: string;
  value: number;
  /** Text at the bar tip; defaults to the value. */
  valueText?: string;
  /** Secondary text under the label. */
  note?: string;
  /** CSS colour (a var()) for the bar; identity also comes from the label. */
  color?: string;
  /** Extra words for screen readers. */
  describe?: string;
}

/**
 * Horizontal bars in HTML: every row is a button, so bars are keyboard accessible and open their analysis.
 * Thin bars (12px) with a rounded data end, value at the tip, recessive track.
 */
export function HBars({
  data,
  onOpen,
  max,
  labelWidth = "9.5rem",
}: {
  data: BarDatum[];
  onOpen?: (d: BarDatum) => void;
  max?: number;
  labelWidth?: string;
}) {
  const top = max ?? Math.max(1, ...data.map((d) => d.value));
  return (
    <ul className="hbars" style={{ ["--label-w" as string]: labelWidth }}>
      {data.map((d) => {
        const w = top > 0 ? Math.max(d.value > 0 ? 0.8 : 0, (d.value / top) * 100) : 0;
        const body = (
          <>
            <span className="hbars__label">
              <span className="hbars__name">{d.label}</span>
              {d.note && <span className="hbars__note">{d.note}</span>}
            </span>
            <span className="hbars__track">
              <span className="hbars__bar" style={{ width: `calc((100% - 4.5rem) * ${(w / 100).toFixed(4)})`, background: d.color ?? "var(--accent)" }} />
              <span className="hbars__value">{d.valueText ?? d.value}</span>
            </span>
          </>
        );
        return (
          <li key={d.id}>
            {onOpen ? (
              <button
                type="button"
                className="hbars__row"
                onClick={() => onOpen(d)}
                aria-label={`${d.label}: ${d.valueText ?? d.value}${d.describe ? `, ${d.describe}` : ""}. Open analysis`}
              >
                {body}
              </button>
            ) : (
              <div className="hbars__row">{body}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/** Vertical columns in HTML (histogram buckets), each a button. Value on the cap, label underneath. */
export function Columns({
  data,
  onOpen,
  height = 180,
  footer,
}: {
  data: BarDatum[];
  onOpen?: (d: BarDatum) => void;
  height?: number;
  footer?: ReactNode;
}) {
  const top = Math.max(1, ...data.map((d) => d.value));
  return (
    <div className="cols">
      <ul className="cols__plot" style={{ height }}>
        {data.map((d) => {
          const h = (d.value / top) * 100;
          const inner = (
            <>
              <span className="cols__value">{d.valueText ?? d.value}</span>
              <span className="cols__bar" style={{ height: `${Math.max(d.value > 0 ? 1.5 : 0, h)}%`, background: d.color ?? "var(--accent)" }} />
            </>
          );
          return (
            <li key={d.id} className="cols__slot">
              {onOpen ? (
                <button
                  type="button"
                  className="cols__btn"
                  onClick={() => onOpen(d)}
                  aria-label={`${d.label}: ${d.valueText ?? d.value}${d.describe ? `, ${d.describe}` : ""}. Open analysis`}
                >
                  {inner}
                </button>
              ) : (
                <div className="cols__btn">{inner}</div>
              )}
            </li>
          );
        })}
      </ul>
      <ul className="cols__axis" aria-hidden="true">
        {data.map((d) => (
          <li key={d.id}>{d.label}</li>
        ))}
      </ul>
      {footer}
    </div>
  );
}

/** Two-or-more bars compared on one scale, with a legend; for "ours vs simple method" figures. */
export function CompareBars({
  rows,
  max,
}: {
  rows: { label: string; value: number | null; text: string; color: string }[];
  max?: number;
}) {
  const top = max ?? Math.max(1e-9, ...rows.map((r) => r.value ?? 0));
  return (
    <ul className="cmp">
      {rows.map((r) => (
        <li key={r.label} className="cmp__row">
          <span className="cmp__label">
            <span className="cmp__swatch" style={{ background: r.color }} aria-hidden="true" />
            {r.label}
          </span>
          <span className="cmp__track">
            <span className="cmp__bar" style={{ width: `${r.value == null ? 0 : Math.min(100, (r.value / top) * 100)}%`, background: r.color }} />
          </span>
          <span className="cmp__value">{r.text}</span>
        </li>
      ))}
    </ul>
  );
}

/** Thin segmented bar: one whole split into parts (no text inside, labels live in the legend). */
export function SegBar({ parts, label }: { parts: { value: number; color: string; name: string }[]; label: string }) {
  const total = parts.reduce((a, p) => a + p.value, 0);
  if (total <= 0) return null;
  return (
    <span className="segbar" role="img" aria-label={label}>
      {parts
        .filter((p) => p.value > 0)
        .map((p) => (
          <span key={p.name} className="segbar__part" style={{ flexGrow: p.value, background: p.color }} />
        ))}
    </span>
  );
}
