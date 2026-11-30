import type { ReactNode } from "react";
import { IS_STATIC } from "../api";
import type { Band, Health } from "../analytics";
import { fmtPct } from "../format";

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

/** SKU code as the label with "Foods · Dept 1" underneath; a button when it opens the SKU analysis. */
export function ItemCell({ sku, sub, onOpen }: { sku: string; sub: string; onOpen?: () => void }) {
  const inner = (
    <>
      <span className="item__name">{sku}</span>
      <span className="item__sub">{sub}</span>
    </>
  );
  return onOpen ? (
    <button type="button" className="item item--link" onClick={onOpen} aria-label={`Open analysis for ${sku}, ${sub}`}>
      {inner}
    </button>
  ) : (
    <span className="item">{inner}</span>
  );
}

const BAND_WORD: Record<Band, string> = { likely: "Likely", watch: "Watch", ok: "OK" };

export function bandOfProb(p: number): Band {
  return p >= 0.5 ? "likely" : p >= 0.25 ? "watch" : "ok";
}

/** Chance of running out as an inline bar plus the figure; the band word carries meaning without colour. */
export function RiskBar({ prob, flag }: { prob: number | null; flag?: boolean | null }) {
  if (prob == null) {
    return flag ? <BandTag band="likely" text="at risk (stock check)" /> : <span className="muted">—</span>;
  }
  const band = bandOfProb(prob);
  return (
    <span className={`riskbar riskbar--${band}`} title={`${BAND_WORD[band]}: ${fmtPct(prob)} chance in 7 days`}>
      <span className="riskbar__track" aria-hidden="true">
        <span className="riskbar__fill" style={{ width: `${Math.max(2, Math.round(prob * 100))}%` }} />
      </span>
      <span className="riskbar__pct">{fmtPct(prob)}</span>
    </span>
  );
}

export function BandTag({ band, text }: { band: Band; text?: string }) {
  return (
    <span className={`tag tag--${band}`}>
      <span className="tag__dot" aria-hidden="true" />
      {text ?? BAND_WORD[band]}
    </span>
  );
}

const HEALTH_ICON: Record<Health, string> = { ok: "✓", watch: "!", act: "✕", none: "–" };
const HEALTH_WORD: Record<Health, string> = { ok: "OK", watch: "Watch", act: "Act", none: "Not measured" };

/** Status with an icon and a word, never colour alone. */
export function HealthTag({ health, text }: { health: Health; text?: string }) {
  return (
    <span className={`health health--${health}`}>
      <span className="health__icon" aria-hidden="true">
        {HEALTH_ICON[health]}
      </span>
      {text ?? HEALTH_WORD[health]}
    </span>
  );
}

/** Dashboard card: title + one-line caption, an "Open analysis" button, and the chart/table body. */
export function Card({
  title,
  caption,
  onOpen,
  openLabel = "Details",
  className = "",
  children,
  id,
}: {
  title: string;
  caption?: ReactNode;
  onOpen?: () => void;
  openLabel?: string;
  className?: string;
  children: ReactNode;
  id: string;
}) {
  return (
    <section className={`card ${className}`} aria-labelledby={`${id}-title`}>
      <header className="card__head">
        <div>
          <h2 className="card__title" id={`${id}-title`}>
            {title}
          </h2>
          {caption && <p className="card__caption">{caption}</p>}
        </div>
        {onOpen && (
          <button type="button" className="btn btn--ghost btn--sm card__open" onClick={onOpen} aria-label={`Open analysis: ${title}`}>
            {openLabel}
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <path d="M4.5 2.5 8 6l-3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </button>
        )}
      </header>
      <div className="card__body">{children}</div>
    </section>
  );
}

/** A small labelled figure, used in modal KPI strips. */
export function Stat({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="stat">
      <div className="stat__label">{label}</div>
      <div className="stat__value">{value}</div>
      {note && <div className="stat__note">{note}</div>}
    </div>
  );
}

/** One-line plain explanation under a technical term. */
export function Term({ name, children }: { name: string; children: ReactNode }) {
  return (
    <p className="term">
      <strong>{name}</strong> {children}
    </p>
  );
}

/** Signed change with an arrow; `goodWhenUp` sets which direction reads as good. */
export function Delta({ value, goodWhenUp = true, suffix }: { value: number | null; goodWhenUp?: boolean; suffix?: string }) {
  if (value == null || !Number.isFinite(value)) return null;
  const p = Math.round(value * 100);
  const dirn = p > 0 ? "up" : p < 0 ? "down" : "flat";
  const good = dirn === "flat" ? "flat" : (dirn === "up") === goodWhenUp ? "good" : "bad";
  return (
    <span className={`delta delta--${good}`}>
      <span aria-hidden="true">{dirn === "up" ? "▲" : dirn === "down" ? "▼" : "■"}</span>
      {p === 0 ? "±0%" : `${p > 0 ? "+" : "−"}${Math.abs(p)}%`}
      {suffix && <span className="delta__suffix"> {suffix}</span>}
    </span>
  );
}
