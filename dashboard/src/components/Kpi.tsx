import type { ReactNode } from "react";

/**
 * KPI tile: label, big figure (+ unit), a delta or secondary line, a caption saying what it means,
 * and an optional mini visual. The whole tile is one button that opens the deep analysis.
 */
export function KpiTile({
  label,
  value,
  unit,
  delta,
  caption,
  visual,
  onOpen,
  tone,
}: {
  label: string;
  value: ReactNode;
  unit?: ReactNode;
  delta?: ReactNode;
  caption: ReactNode;
  visual?: ReactNode;
  onOpen: () => void;
  /** Marks a tile that needs attention with a side rule (the text says why). */
  tone?: "alert";
}) {
  return (
    <button type="button" className={`kpi${tone ? ` kpi--${tone}` : ""}`} onClick={onOpen}>
      <span className="kpi__label">{label}</span>
      <span className="kpi__main">
        <span className="kpi__value">{value}</span>
        {unit && <span className="kpi__unit">{unit}</span>}
      </span>
      {delta && <span className="kpi__delta">{delta}</span>}
      {visual && <span className="kpi__visual">{visual}</span>}
      <span className="kpi__caption">{caption}</span>
      <span className="kpi__go" aria-hidden="true">
        Analysis
        <svg width="10" height="10" viewBox="0 0 12 12">
          <path d="M4.5 2.5 8 6l-3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </span>
    </button>
  );
}
