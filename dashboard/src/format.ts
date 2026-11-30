const intFmt = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

export const DASH = "—";

const isNum = (v: number | null | undefined): v is number => typeof v === "number" && Number.isFinite(v);

/** Units are always whole numbers for people: 1,234. */
export function fmtUnits(v: number | null | undefined): string {
  return isNum(v) ? intFmt.format(Math.round(v)) : DASH;
}

/** Fractions (0.123) as whole percentages ("12%"), or with decimals if asked. */
/** Headline figures: 1,284 / 12.9K / 4.2M. */
export function fmtCompact(v: number | null | undefined): string {
  if (!isNum(v)) return DASH;
  const a = Math.abs(v);
  if (a < 10_000) return intFmt.format(Math.round(v));
  if (a < 1_000_000) return `${(v / 1000).toFixed(a < 100_000 ? 1 : 0)}K`;
  return `${(v / 1_000_000).toFixed(1)}M`;
}

export function fmtPct(v: number | null | undefined, digits = 0): string {
  return isNum(v) ? `${(v * 100).toFixed(digits)}%` : DASH;
}

export function fmtNum(v: number | null | undefined, digits = 3): string {
  return isNum(v) ? v.toFixed(digits) : DASH;
}

function parseDate(iso: string): Date | null {
  // Bare YYYY-MM-DD is a calendar date; read it as UTC so it never shifts by timezone.
  const d = /^\d{4}-\d{2}-\d{2}$/.test(iso) ? new Date(`${iso}T00:00:00Z`) : new Date(iso);
  return Number.isNaN(d.getTime()) ? null : d;
}

const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function parts(iso: string) {
  const d = parseDate(iso);
  if (!d) return null;
  const utc = /^\d{4}-\d{2}-\d{2}$/.test(iso);
  return {
    wd: WEEKDAYS[utc ? d.getUTCDay() : d.getDay()],
    day: utc ? d.getUTCDate() : d.getDate(),
    mon: MONTHS[utc ? d.getUTCMonth() : d.getMonth()],
    year: utc ? d.getUTCFullYear() : d.getFullYear(),
  };
}

/** "Thu 18 Apr 2013" */
export function fmtDay(iso: string | null | undefined): string {
  const p = iso ? parts(iso) : null;
  return p ? `${p.wd} ${p.day} ${p.mon} ${p.year}` : DASH;
}

/** "18 Apr" */
export function fmtDayShort(iso: string | null | undefined): string {
  const p = iso ? parts(iso) : null;
  return p ? `${p.day} ${p.mon}` : DASH;
}

/** "18 Apr 2013" */
export function fmtDate(iso: string | null | undefined): string {
  const p = iso ? parts(iso) : null;
  return p ? `${p.day} ${p.mon} ${p.year}` : DASH;
}

export function fmtDateTime(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const d = parseDate(iso);
  if (!d) return iso;
  if (/^\d{4}-\d{2}-\d{2}$/.test(iso)) return fmtDate(iso);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}, ${hh}:${mm}`;
}

/** Whole days between an ISO timestamp and now. */
export function daysAgo(iso: string | null | undefined): number | null {
  const d = iso ? parseDate(iso) : null;
  return d ? Math.floor((Date.now() - d.getTime()) / 86_400_000) : null;
}

const WEEKDAYS_LONG = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

/** Calendar date plus n days, as YYYY-MM-DD. */
export function addDays(iso: string, n: number): string | null {
  const d = parseDate(iso);
  if (!d) return null;
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

/** "Monday" */
export function fmtWeekday(iso: string | null | undefined): string {
  const d = iso ? parseDate(iso) : null;
  return d ? WEEKDAYS_LONG[d.getUTCDay()] : DASH;
}

/** Signed whole percentage of a fraction: "+6%", "−14%". */
export function fmtChange(v: number | null | undefined): string {
  if (!isNum(v)) return DASH;
  const p = Math.round(v * 100);
  return p === 0 ? "±0%" : `${p > 0 ? "+" : "−"}${Math.abs(p)}%`;
}
