import type { ReactNode } from "react";
import { IS_STATIC } from "../api";
import type { Risk, Tone } from "../plain";
import { riskNote } from "../plain";

export const NO_DATA = "No forecasts yet. They appear after the first daily update.";

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <p className="state" role="status" aria-live="polite">
      {label}
    </p>
  );
}

export function ErrorBox({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  return (
    <div className="state state--error" role="alert">
      <p>
        {IS_STATIC
          ? "Couldn't load figures from the snapshot. Try reloading the page."
          : "Couldn't load figures. Check the forecasting service is running."}
        <span className="state__detail">{error.message}</span>
      </p>
      {onRetry && (
        <button type="button" className="btn" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Empty({ title = NO_DATA, children }: { title?: string; children?: ReactNode }) {
  return (
    <div className="state">
      <p>{title}</p>
      {children && <div className="state__detail">{children}</div>}
    </div>
  );
}

/** Page heading: a short title and an optional dateline. */
export function PageHead({ title, dateline, children }: { title: ReactNode; dateline?: ReactNode; children?: ReactNode }) {
  return (
    <header className="pagehead">
      <h1 className="pagehead__title">{title}</h1>
      {dateline && <p className="pagehead__dateline">{dateline}</p>}
      {children}
    </header>
  );
}

/** Terse summary lines. A line that needs action gets a thin coloured rule, not a dot. */
export function Lead({ lines }: { lines: { text: ReactNode; tone?: Tone }[] }) {
  if (lines.length === 0) return null;
  return (
    <ul className="lead">
      {lines.map((l, i) => (
        <li key={i} className={l.tone === "red" || l.tone === "amber" ? `lead__line lead__line--${l.tone}` : "lead__line"}>
          {l.text}
        </li>
      ))}
    </ul>
  );
}

/** Report section: a small label on the left, content on the right, separated by a hairline. */
export function Section({
  label,
  aside,
  children,
  id,
}: {
  label: string;
  aside?: ReactNode;
  children: ReactNode;
  id?: string;
}) {
  return (
    <section className="sec" aria-labelledby={id}>
      <div className="sec__side">
        <h2 className="sec__label" id={id}>
          {label}
        </h2>
        {aside && <div className="sec__aside">{aside}</div>}
      </div>
      <div className="sec__body">{children}</div>
    </section>
  );
}

/** The one big number in a section. */
export function Big({ value, unit }: { value: ReactNode; unit?: ReactNode }) {
  return (
    <p className="big">
      <span className="big__value">{value}</span>
      {unit && <span className="big__unit">{unit}</span>}
    </p>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="note">{children}</p>;
}

/** SKU code as the label, "Foods · Dept 1" underneath, plus a risk note when action is needed. */
export function ItemCell({ sku, sub, risk }: { sku: string; sub: string; risk?: Risk }) {
  const note = risk ? riskNote(risk) : null;
  return (
    <span className="item">
      <span className="item__name">{sku}</span>
      <span className="item__sub">{sub}</span>
      {note && risk && <span className={`item__flag item__flag--${risk.tone}`}>{note}</span>}
    </span>
  );
}

/** Footnote shown once per page where the stockout chance first appears. */
export const RISK_FOOTNOTE =
  "Chance of running out comes from a model trained on simulated stock levels (3-day delivery, weekly ordering).";

/**
 * Stockout chance as a right-aligned figure: brick red at 50%+ (with the word "likely"),
 * amber from 25%, plain below. Falls back to the simple stock check when the model hasn't scored the item.
 */
export function RiskPct({ prob, flag }: { prob: number | null; flag?: boolean | null }) {
  if (prob == null) {
    if (flag) return <span className="pct pct--red">at risk</span>;
    return <span className="pct pct--none">—</span>;
  }
  const p = Math.round(prob * 100);
  const tone = prob >= 0.5 ? "red" : prob >= 0.25 ? "amber" : "plain";
  return (
    <span className={`pct pct--${tone}`}>
      {prob >= 0.5 && <span className="pct__word">likely </span>}
      {p}%
    </span>
  );
}

/** Status as a word; coloured only when it asks for action. */
export function StatusWord({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className={`word word--${tone}`}>{children}</span>;
}
