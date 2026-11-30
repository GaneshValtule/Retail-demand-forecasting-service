// Client-side aggregations over the joined item rows (items + recommendations) and the API metrics.
// Pure functions, no React: memoise at the call site. Also bundled on its own for data checks in node.
import type { MetricsResponse, OverviewResponse } from "./api";
import { addDays } from "./format";
import { categoryName, NO_SALES_DAYS, productLabel, segmentName, type ProductRow } from "./plain";

// ---------- Filters ----------

export const CATEGORIES = [
  { id: "", label: "All" },
  { id: "FOODS", label: "Foods" },
  { id: "HOBBIES", label: "Hobbies" },
  { id: "HOUSEHOLD", label: "Household" },
] as const;

export type CatFilter = "" | "FOODS" | "HOBBIES" | "HOUSEHOLD";

export function parseCat(v: string | null | undefined): CatFilter {
  const u = (v ?? "").toUpperCase();
  return u === "FOODS" || u === "HOBBIES" || u === "HOUSEHOLD" ? u : "";
}

export function filterByCat(rows: ProductRow[], cat: CatFilter): ProductRow[] {
  return cat ? rows.filter((r) => r.catId === cat) : rows;
}

// ---------- Risk bands ----------

export type Band = "likely" | "watch" | "ok";
export const BANDS: { id: Band; label: string; long: string }[] = [
  { id: "likely", label: "Likely", long: "Likely to run out (50%+ chance in 7 days)" },
  { id: "watch", label: "Watch", long: "Worth watching (25–50% chance)" },
  { id: "ok", label: "OK", long: "Unlikely to run out (under 25%)" },
];

/** Model chance first; the simple stock check stands in when an item has no score. */
export function bandOf(r: ProductRow): Band | null {
  if (r.riskLevel >= 3) return "likely";
  if (r.riskLevel === 2) return "watch";
  if (r.riskLevel === 1) return "ok";
  return null;
}

export interface RiskMix {
  likely: number;
  watch: number;
  ok: number;
  unknown: number;
  total: number;
}

export function riskMix(rows: ProductRow[]): RiskMix {
  const m: RiskMix = { likely: 0, watch: 0, ok: 0, unknown: 0, total: rows.length };
  for (const r of rows) {
    const b = bandOf(r);
    if (b) m[b] += 1;
    else m.unknown += 1;
  }
  return m;
}

/** Highest chance of running out first, then the larger order. */
export function byRisk(a: ProductRow, b: ProductRow): number {
  return (b.riskScore ?? -1) - (a.riskScore ?? -1) || (b.order ?? 0) - (a.order ?? 0);
}

export function topAtRisk(rows: ProductRow[], n = 10): ProductRow[] {
  return rows
    .filter((r) => r.riskScore != null)
    .slice()
    .sort(byRisk)
    .slice(0, n);
}

// ---------- Orders ----------

export interface OrderSummary {
  lines: number;
  units: number;
  /** Lines among the rows that have a recommendation at all. */
  scored: number;
}

export function orderSummary(rows: ProductRow[]): OrderSummary {
  let lines = 0;
  let units = 0;
  let scored = 0;
  for (const r of rows) {
    if (r.order == null) continue;
    scored += 1;
    if (r.order > 0) {
      lines += 1;
      units += r.order;
    }
  }
  return { lines, units, scored };
}

// ---------- Cover ----------

export interface CoverBucket {
  id: string;
  label: string;
  min: number;
  max: number;
  count: number;
}

export const COVER_BUCKETS: Omit<CoverBucket, "count">[] = [
  { id: "0-3", label: "0–3 days", min: 0, max: 3 },
  { id: "3-7", label: "3–7 days", min: 3, max: 7 },
  { id: "7-14", label: "7–14 days", min: 7, max: 14 },
  { id: "14-28", label: "14–28 days", min: 14, max: 28 },
  { id: "28+", label: "28+ days", min: 28, max: Infinity },
];

export const NO_SALES_BUCKET = "none";

/** Bucket id for a row's days of cover, NO_SALES_BUCKET when no sales are expected, null when unknown. */
export function coverBucketOf(d: number | null): string | null {
  if (d == null) return null;
  if (d >= NO_SALES_DAYS) return NO_SALES_BUCKET;
  for (const b of COVER_BUCKETS) if (d >= b.min && d < b.max) return b.id;
  return null;
}

export function coverLabel(id: string): string {
  if (id === NO_SALES_BUCKET) return "No sales expected";
  return COVER_BUCKETS.find((b) => b.id === id)?.label ?? id;
}

export function coverBuckets(rows: ProductRow[]): { buckets: CoverBucket[]; noSales: number; unknown: number } {
  const counts = new Map<string, number>();
  let noSales = 0;
  let unknown = 0;
  for (const r of rows) {
    const b = coverBucketOf(r.daysLeft);
    if (b == null) unknown += 1;
    else if (b === NO_SALES_BUCKET) noSales += 1;
    else counts.set(b, (counts.get(b) ?? 0) + 1);
  }
  return { buckets: COVER_BUCKETS.map((b) => ({ ...b, count: counts.get(b.id) ?? 0 })), noSales, unknown };
}

/** Median days of cover over items that are expected to sell. */
export function medianCover(rows: ProductRow[]): number | null {
  const v = rows
    .map((r) => r.daysLeft)
    .filter((d): d is number => d != null && d < NO_SALES_DAYS)
    .sort((a, b) => a - b);
  if (v.length === 0) return null;
  const mid = Math.floor(v.length / 2);
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
}

// ---------- Sales ----------

const sum = (xs: number[]) => xs.reduce((a, x) => a + x, 0);

export interface SalesSummary {
  /** Expected units, next 28 days (sum of item forecasts). */
  next28: number | null;
  /** Units sold, last 4 complete weeks (sum of the items' weekly trend). */
  last28: number | null;
  /** next28 / last28 - 1 */
  change: number | null;
  /** Units sold per week, last 8 weeks, oldest first ([] when unknown). */
  weekly: number[];
}

export function salesSummary(rows: ProductRow[]): SalesSummary {
  const withTrend = rows.filter((r) => r.trend.length > 0);
  const weekly: number[] = [];
  if (withTrend.length > 0) {
    const n = Math.max(...withTrend.map((r) => r.trend.length));
    for (let k = 0; k < n; k++) {
      // Align on the latest week: a shorter trend is missing its oldest weeks.
      weekly.push(sum(withTrend.map((r) => r.trend[r.trend.length - n + k] ?? 0)));
    }
  }
  const scored = rows.filter((r) => r.expected28 != null);
  const next28 = scored.length ? sum(scored.map((r) => r.expected28 ?? 0)) : null;
  const last28 = weekly.length >= 4 ? sum(weekly.slice(-4)) : null;
  return {
    next28,
    last28,
    change: next28 != null && last28 != null && last28 > 0 ? next28 / last28 - 1 : null,
    weekly,
  };
}

export interface WeekPoint {
  /** Last day of the week, YYYY-MM-DD (null when the as-of date is unknown). */
  end: string | null;
  label: string;
  units: number;
  kind: "actual" | "expected";
}

/**
 * Weekly series for a slice: the last 8 weeks sold (items' trend_8w, which ends on `asOf`) plus the
 * next 4 weeks expected, each a quarter of the 28-day forecast (forecasts are per item, not per day, here).
 * Expected weeks end 7, 14, 21 and 28 days after the forecast run date (`runDate`, falling back to `asOf`).
 */
export function weeklySeries(rows: ProductRow[], asOf: string | null, runDate?: string | null): WeekPoint[] {
  const s = salesSummary(rows);
  const out: WeekPoint[] = [];
  const n = s.weekly.length;
  s.weekly.forEach((units, k) => {
    const end = asOf ? addDays(asOf, -7 * (n - 1 - k)) : null;
    out.push({ end, label: end ? shortDate(end) : `wk ${k - n + 1}`, units, kind: "actual" });
  });
  if (s.next28 != null) {
    for (let k = 1; k <= 4; k++) {
      const base = runDate ?? asOf;
      const end = base ? addDays(base, 7 * k) : null;
      out.push({ end, label: end ? shortDate(end) : `+${k} wk`, units: s.next28 / 4, kind: "expected" });
    }
  }
  return out;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function shortDate(iso: string): string {
  const [, m, d] = iso.split("-").map(Number);
  return `${d} ${MONTHS[m - 1]}`;
}

/** Store daily series split into history and forecast, with the latest actual date as "today". */
export function storeSeries(ov: OverviewResponse | null | undefined) {
  const series = ov?.series ?? [];
  let today: string | null = null;
  for (const p of series) if (p.actual != null) today = p.date;
  return { series, today };
}

// ---------- Slices: departments, categories, segments ----------

export interface SliceStats {
  id: string;
  label: string;
  /** Category id the slice belongs to ("" for mixed slices such as segments). */
  catId: string;
  items: number;
  expected28: number;
  last28: number | null;
  change: number | null;
  orderLines: number;
  orderUnits: number;
  likely: number;
  watch: number;
  medianCover: number | null;
}

export function sliceStats(id: string, label: string, catId: string, rows: ProductRow[]): SliceStats {
  const s = salesSummary(rows);
  const o = orderSummary(rows);
  const mix = riskMix(rows);
  return {
    id,
    label,
    catId,
    items: rows.length,
    expected28: s.next28 ?? 0,
    last28: s.last28,
    change: s.change,
    orderLines: o.lines,
    orderUnits: o.units,
    likely: mix.likely,
    watch: mix.watch,
    medianCover: medianCover(rows),
  };
}

function groupBy(rows: ProductRow[], key: (r: ProductRow) => string | null): Map<string, ProductRow[]> {
  const m = new Map<string, ProductRow[]>();
  for (const r of rows) {
    const k = key(r);
    if (k == null) continue;
    const list = m.get(k);
    if (list) list.push(r);
    else m.set(k, [r]);
  }
  return m;
}

/** "FOODS_3" -> "Foods · Dept 3" */
export function deptLabel(deptId: string): string {
  return productLabel(`${deptId}_000`).sub;
}

export function byDept(rows: ProductRow[]): SliceStats[] {
  const g = groupBy(rows, (r) => r.deptId || null);
  return Array.from(g, ([id, rs]) => sliceStats(id, deptLabel(id), rs[0].catId, rs)).sort((a, b) =>
    a.id.localeCompare(b.id, undefined, { numeric: true }),
  );
}

export function byCategory(rows: ProductRow[]): SliceStats[] {
  const g = groupBy(rows, (r) => r.catId || null);
  return Array.from(g, ([id, rs]) => sliceStats(id, categoryName(id), id, rs)).sort((a, b) => a.id.localeCompare(b.id));
}

export function bySegment(rows: ProductRow[]): SliceStats[] {
  const g = groupBy(rows, (r) => r.segmentId);
  return Array.from(g, ([id, rs]) => sliceStats(id, segmentName(id) ?? id, "", rs)).sort((a, b) => b.items - a.items);
}

export function rowsForDept(rows: ProductRow[], deptId: string): ProductRow[] {
  return rows.filter((r) => r.deptId === deptId);
}

// ---------- Model metrics ----------

export const RANGE_TARGET = 0.8;

/** 1 - wrmsse / baseline: 0.28 = 28% less error than the simple method. */
export function accuracyGain(m: MetricsResponse | null | undefined): number | null {
  const bt = m?.backtest;
  if (!bt || bt.wrmsse == null || !bt.baseline_wrmsse) return null;
  return 1 - bt.wrmsse / bt.baseline_wrmsse;
}

/** Share of days actual sales fell inside the likely range: live 28 days, else the backtest. */
export function rangeCoverage(m: MetricsResponse | null | undefined): { value: number | null; source: "live" | "backtest" | null } {
  if (m?.live?.coverage_28d != null) return { value: m.live.coverage_28d, source: "live" };
  if (m?.backtest?.coverage != null) return { value: m.backtest.coverage, source: "backtest" };
  return { value: null, source: null };
}

export type Health = "ok" | "watch" | "act" | "none";

/** PSI in plain words. */
export function psiStatus(psi: number | null | undefined): { health: Health; label: string } {
  if (psi == null || !Number.isFinite(psi)) return { health: "none", label: "Not measured" };
  if (psi < 0.1) return { health: "ok", label: "Stable" };
  if (psi < 0.25) return { health: "watch", label: "Some change" };
  return { health: "act", label: "Major shift" };
}

export function driftHealth(m: MetricsResponse | null | undefined): Health {
  const d = m?.drift ?? [];
  if (d.length === 0) return "none";
  const hs = d.map((r) => psiStatus(r.psi).health);
  return hs.includes("act") ? "act" : hs.includes("watch") ? "watch" : "ok";
}

/** Model's "likely" vs the simple stock check on today's items. */
export function ruleAgreement(rows: ProductRow[]) {
  const t = { both: 0, modelOnly: 0, ruleOnly: 0, neither: 0, compared: 0 };
  for (const r of rows) {
    if (r.riskProb == null || r.ruleFlag == null) continue;
    t.compared += 1;
    const m = r.riskProb >= 0.5;
    if (m && r.ruleFlag) t.both += 1;
    else if (m) t.modelOnly += 1;
    else if (r.ruleFlag) t.ruleOnly += 1;
    else t.neither += 1;
  }
  return t;
}
