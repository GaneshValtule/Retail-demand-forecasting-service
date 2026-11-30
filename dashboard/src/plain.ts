// Turns API codes and numbers into words a store manager understands.
import type { ItemSummary, RecommendationRow } from "./api";

const titleCase = (s: string) => s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();

const CATEGORY_NAMES: Record<string, string> = {
  FOODS: "Foods",
  HOBBIES: "Hobbies",
  HOUSEHOLD: "Household",
};

export function categoryName(cat: string | null | undefined): string {
  if (!cat) return "Other";
  return CATEGORY_NAMES[cat.toUpperCase()] ?? titleCase(cat.replace(/_/g, " "));
}

/** FOODS_1 -> "Dept 1" */
export function deptName(dept: string | null | undefined): string {
  if (!dept) return "";
  const m = /_(\d+)$/.exec(dept);
  return m ? `Dept ${Number(m[1])}` : dept;
}

/**
 * Product label. The SKU code (FOODS_1_001) is the primary label, as store staff read it;
 * `sub` is the secondary line, e.g. "Foods · Dept 1". Category/dept fall back to the SKU's parts.
 */
export function productLabel(
  id: string,
  cat?: string | null,
  dept?: string | null,
): { sku: string; category: string; dept: string; sub: string } {
  const m = /^([A-Za-z]+)_(\d+)_/.exec(id);
  const category = categoryName(cat || m?.[1]);
  const d = deptName(dept || (m ? `${m[1]}_${m[2]}` : ""));
  return { sku: id, category, dept: d, sub: d ? `${category} · ${d}` : category };
}

const SEGMENT_WORDS: Record<string, string> = {
  intermittent: "occasional",
  sporadic: "occasional",
  erratic: "unpredictable",
  lumpy: "irregular",
  smooth: "steady",
  stable: "steady",
  volatile: "changeable",
  seasonal: "seasonal",
};

/** fast_steady -> "Fast, steady seller"; "3" -> "Sales pattern group 3". */
export function segmentName(seg: string | null | undefined): string | null {
  if (!seg) return null;
  const s = seg.trim();
  if (/^\d+$/.test(s)) return `Sales pattern group ${s}`;
  const words = s
    .split(/[_\-\s]+/)
    .filter(Boolean)
    .map((w) => SEGMENT_WORDS[w.toLowerCase()] ?? w.toLowerCase())
    .filter((w) => w !== "seller" && w !== "sellers");
  if (words.length === 0) return null;
  const phrase = words.join(", ");
  return `${titleCase(phrase.charAt(0)) + phrase.slice(1)} seller`;
}

const STATE_NAMES: Record<string, string> = { CA: "California", TX: "Texas", WI: "Wisconsin" };
export const stateName = (s: string) => STATE_NAMES[s] ?? s;

// ---------- Risk ----------

export type Tone = "red" | "amber" | "green" | "neutral";

export interface Risk {
  /** 3 = may run out, 2 = medium, 1 = low/OK, 0 = unknown */
  level: 0 | 1 | 2 | 3;
  label: string;
  tone: Tone;
  /** "model" = predicted chance; "rule" = simple stock check fallback */
  source: "model" | "rule" | "none";
  prob: number | null;
}

export const HIGH_RISK = 0.5;
export const MEDIUM_RISK = 0.25;

export function riskOf(prob: number | null | undefined, flag: boolean | null | undefined): Risk {
  if (prob != null && Number.isFinite(prob)) {
    if (prob >= HIGH_RISK) return { level: 3, label: "Likely short", tone: "red", source: "model", prob };
    if (prob >= MEDIUM_RISK) return { level: 2, label: "Watch", tone: "amber", source: "model", prob };
    return { level: 1, label: "OK", tone: "green", source: "model", prob };
  }
  if (flag != null) {
    return flag
      ? { level: 3, label: "Likely short", tone: "red", source: "rule", prob: null }
      : { level: 1, label: "OK", tone: "green", source: "rule", prob: null };
  }
  return { level: 0, label: "", tone: "neutral", source: "none", prob: null };
}

/** Text shown under an item name when it needs action, e.g. "Likely short (62%)". */
export function riskNote(r: Risk): string | null {
  if (r.level < 2) return null;
  return r.prob != null ? `${r.label} (${Math.round(r.prob * 100)}% chance in 7 days)` : `${r.label} before next delivery`;
}

export const needsAttention = (r: Risk) => r.level >= 2;

// ---------- Product rows (items + recommendations joined) ----------

/** Stand-in for "no sales expected", so sorting stays numeric. */
export const NO_SALES_DAYS = 9999;

export interface ProductRow {
  /** SKU code, also the primary label. */
  id: string;
  category: string;
  /** "Dept 1" */
  dept: string;
  /** Secondary label: "Foods · Dept 1" */
  sub: string;
  /** Raw codes: "FOODS", "FOODS_3", "fast_steady" (segment null when not grouped). */
  catId: string;
  deptId: string;
  segmentId: string | null;
  /** Weekly units, last 8 complete weeks, oldest first ([] when unknown). */
  trend: number[];
  segment: string | null;
  onHand: number | null;
  onOrder: number | null;
  /** Expected units over the next 28 days. */
  expected28: number | null;
  /** High-side demand over delivery time + days until next order. */
  busyDemand: number | null;
  order: number | null;
  risk: Risk;
  riskLevel: number;
  /** Model's chance of running out within 7 days (0–1), null when not scored. */
  riskProb: number | null;
  /** Simple reorder-rule stock check: true = may run out before the next delivery. */
  ruleFlag: boolean | null;
  /** Sort key: the model's chance, falling back to the stock check (0.5 / 0) when unscored. */
  riskScore: number | null;
  /** Days the current stock lasts at the expected rate. */
  daysLeft: number | null;
}

export function daysOfStock(onHand: number | null | undefined, expected28: number | null | undefined): number | null {
  if (onHand == null || expected28 == null) return null;
  if (onHand <= 0) return 0;
  const perDay = expected28 / 28;
  if (perDay < 0.01) return NO_SALES_DAYS;
  return onHand / perDay;
}

export function buildRows(items: ItemSummary[] = [], recs: RecommendationRow[] = []): ProductRow[] {
  const recById = new Map(recs.map((r) => [r.item_id, r]));
  const seen = new Set<string>();
  const rows: ProductRow[] = [];
  const push = (id: string, item: ItemSummary | undefined, rec: RecommendationRow | undefined) => {
    const cat = item?.cat_id ?? rec?.cat_id ?? "";
    const dept = item?.dept_id ?? rec?.dept_id ?? "";
    const onHand = rec?.on_hand ?? item?.on_hand ?? null;
    const expected28 = item ? item.forecast_28d : null;
    const prob = rec?.stockout_prob ?? item?.stockout_prob ?? null;
    const flag = rec?.stockout_flag ?? item?.stockout_flag ?? null;
    const risk = riskOf(prob, flag);
    const label = productLabel(id, cat, dept);
    const parts = id.split("_");
    const seg = item?.segment ?? rec?.segment ?? null;
    rows.push({
      id,
      catId: (cat || parts[0] || "").toUpperCase(),
      deptId: dept || (parts.length >= 2 ? `${parts[0]}_${parts[1]}` : ""),
      segmentId: seg && seg.trim() ? seg : null,
      category: label.category,
      dept: label.dept,
      sub: label.sub,
      trend: Array.isArray(item?.trend_8w) ? item.trend_8w : [],
      segment: segmentName(item?.segment ?? rec?.segment),
      onHand,
      onOrder: rec?.on_order ?? null,
      expected28,
      busyDemand: rec?.demand_q90 ?? null,
      order: rec?.order_qty ?? null,
      risk,
      riskLevel: risk.level,
      riskProb: prob != null && Number.isFinite(prob) ? prob : null,
      ruleFlag: flag,
      riskScore: prob != null && Number.isFinite(prob) ? prob : flag == null ? null : flag ? 0.5 : 0,
      daysLeft: daysOfStock(onHand, expected28),
    });
    seen.add(id);
  };
  for (const it of items) push(it.item_id, it, recById.get(it.item_id));
  for (const r of recs) if (!seen.has(r.item_id)) push(r.item_id, undefined, r);
  return rows;
}

/** Table form, in days: "out", "<1", "4", "90+", "no sales". */
export function daysShort(d: number | null): string {
  if (d == null) return "—";
  if (d >= NO_SALES_DAYS) return "no sales";
  if (d <= 0) return "out";
  if (d < 1) return "<1";
  if (d > 90) return "90+";
  return String(Math.round(d));
}

/** Terse form: "~13 days of cover". */
export function coverText(d: number | null): string {
  if (d == null) return "cover unknown";
  if (d >= NO_SALES_DAYS) return "no sales expected";
  if (d <= 0) return "out of stock";
  if (d < 1) return "under a day of cover";
  if (d > 90) return "90+ days of cover";
  const n = Math.round(d);
  return `~${n} day${n === 1 ? "" : "s"} of cover`;
}

export const plural = (n: number, one: string, many = `${one}s`) => (n === 1 ? one : many);
