// Typed client for the forecasting API.
//
// Two build-time modes (VITE_DATA_MODE):
//  - "live" (default): GET ${API_BASE}/items?store=CA_1 etc. against the FastAPI service.
//  - "static": the same responses read from a daily JSON snapshot, e.g. ${API_BASE}/stores/CA_1/items.json.
//
// API_BASE comes from VITE_API_BASE (default "/api" live, "./data" static). A relative value is resolved
// against the app root (origin + Vite BASE_URL), never against the current route, so deep links such as
// /products/FOODS_1_001 still fetch <root>/data/... . Absolute paths and full URLs are used as given.

export const DATA_MODE: "live" | "static" = import.meta.env.VITE_DATA_MODE === "static" ? "static" : "live";
export const IS_STATIC = DATA_MODE === "static";

function resolveBase(raw: string | undefined): string {
  const value = raw && raw.trim() !== "" ? raw.trim() : IS_STATIC ? "./data" : "/api";
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(value) || value.startsWith("/")) return value.replace(/\/+$/, "");
  // Relative: resolve against the app root, e.g. https://host/app/ + "./data" -> https://host/app/data
  const root = new URL(import.meta.env.BASE_URL || "/", window.location.origin);
  return new URL(value.replace(/\/*$/, "/"), root).href.replace(/\/+$/, "");
}

export const API_BASE = resolveBase(import.meta.env.VITE_API_BASE);

export type ISODate = string;

export interface Store {
  store_id: string;
  state_id: string;
  n_items: number;
}

export interface ItemSummary {
  item_id: string;
  dept_id: string;
  cat_id: string;
  on_hand: number;
  forecast_28d: number;
  stockout_flag: boolean;
  /** Classifier probability of selling out within 7 days (v2). */
  stockout_prob: number | null;
  /** Demand-pattern segment from K-means clustering (v2). */
  segment: string | null;
  /** Weekly unit sales, last 8 complete weeks, oldest first; [] when no data. May be absent on older APIs. */
  trend_8w?: number[];
}

export interface ItemsResponse {
  store_id: string;
  run_date: ISODate | null;
  items: ItemSummary[];
}

export interface HistoryPoint {
  date: ISODate;
  sales: number;
}

export interface ForecastPoint {
  date: ISODate;
  q10: number;
  q50: number;
  q90: number;
  point: number;
}

export interface ItemRecommendation {
  on_hand: number;
  on_order: number;
  demand_q90: number;
  order_qty: number;
  stockout_flag: boolean;
  stockout_prob: number | null;
}

export interface ForecastResponse {
  store_id: string;
  item_id: string;
  run_date: ISODate | null;
  model_version: string | null;
  segment: string | null;
  history: HistoryPoint[];
  forecast: ForecastPoint[];
  recommendation: ItemRecommendation | null;
}

export interface RecommendationRow extends ItemRecommendation {
  item_id: string;
  dept_id: string;
  cat_id: string;
  segment: string | null;
}

export interface RecommendationsResponse {
  store_id: string;
  run_date: ISODate | null;
  lead_time_days: number | null;
  review_days: number | null;
  items: RecommendationRow[];
}

export interface OverviewPoint {
  date: ISODate;
  actual: number | null;
  q10: number | null;
  q50: number | null;
  q90: number | null;
}

export interface OverviewResponse {
  store_id: string;
  run_date: ISODate | null;
  n_items: number | null;
  n_at_risk: number | null;
  /** Items with stockout_prob >= 0.5 (v2). */
  n_high_risk: number | null;
  series: OverviewPoint[];
}

export interface Backtest {
  wrmsse: number | null;
  baseline_wrmsse: number | null;
  wape: number | null;
  baseline_wape: number | null;
  coverage: number | null;
}

export interface LiveMetrics {
  wape_7d: number | null;
  wape_28d: number | null;
  coverage_28d: number | null;
}

export interface MetricsHistoryPoint {
  date: ISODate;
  wape_7d: number | null;
  wape_28d: number | null;
  coverage_28d: number | null;
}

export interface DriftRow {
  date: ISODate;
  feature: string;
  psi: number | null;
  status: string;
}

export interface Alert {
  level: "warning" | "critical";
  message: string;
}

export interface Promotion {
  created_at: string;
  candidate_version: string | null;
  live_version: string | null;
  promoted: boolean;
  reason: string | null;
}

export interface Anomaly {
  date: ISODate;
  store_id: string;
  /** null for whole store-day anomalies. */
  item_id: string | null;
  kind: "item" | "store_day";
  score: number | null;
  sales: number | null;
  expected: number | null;
}

export interface RiskMetrics {
  pr_auc: number | null;
  baseline_pr_auc: number | null;
  recall_top50: number | null;
}

export interface MetricsResponse {
  model_version: string | null;
  trained_at: string | null;
  backtest: Backtest | null;
  live: LiveMetrics | null;
  history: MetricsHistoryPoint[];
  drift: DriftRow[];
  alerts: Alert[];
  promotions: Promotion[];
  /** Last 30 days, newest first, max 100 (v2). */
  anomalies: Anomaly[];
  /** Stockout classifier metrics of the live model (v2); null until it has run. */
  risk: RiskMetrics | null;
}

export interface HealthResponse {
  status: string;
  db: boolean;
  model_version: string | null;
}

/** snapshot.json, written next to the data files in static mode. */
export interface SnapshotInfo {
  mode: "snapshot";
  generated_at: string | null;
  data_as_of: string | null;
  model_version: string | null;
  stores: string[];
  git_commit: string | null;
}

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

type Params = Record<string, string | undefined | null>;

const enc = (v: string | null | undefined) => encodeURIComponent(v ?? "");

/** Maps an API request onto its snapshot file (static mode). */
export function staticPath(path: string, params: Params = {}): string {
  const store = enc(params.store);
  switch (path) {
    case "/items":
    case "/overview":
    case "/recommendations":
      return `/stores/${store}${path}.json`;
    case "/forecast":
      return `/stores/${store}/forecast/${enc(params.item)}.json`;
    default:
      // /stores, /metrics, /health, /snapshot
      return `${path}.json`;
  }
}

async function get<T>(path: string, params?: Params, signal?: AbortSignal): Promise<T> {
  let url: string;
  if (IS_STATIC) {
    url = `${API_BASE}${staticPath(path, params)}`;
  } else {
    const qs = new URLSearchParams();
    if (params) {
      for (const [k, v] of Object.entries(params)) {
        if (v != null && v !== "") qs.set(k, v);
      }
    }
    const query = qs.toString();
    url = `${API_BASE}${path}${query ? `?${query}` : ""}`;
  }

  let res: Response;
  try {
    res = await fetch(url, { signal, headers: { Accept: "application/json" } });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(
      0,
      IS_STATIC ? "Could not load the snapshot data." : "Could not reach the API. Is the service running?",
    );
  }

  if (IS_STATIC) {
    // A CDN set to serve index.html for unknown paths answers a missing file with 200 + HTML,
    // so anything that isn't JSON counts as "not in this snapshot".
    const type = res.headers.get("content-type") ?? "";
    if (res.status === 404 || res.status === 403 || (res.ok && type.includes("text/html"))) {
      throw new ApiError(404, "Not in this snapshot.");
    }
    if (!res.ok) throw new ApiError(res.status, `${res.status} ${res.statusText}`.trim());
    try {
      return (await res.json()) as T;
    } catch {
      throw new ApiError(404, "Not in this snapshot.");
    }
  }

  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`.trim();
    try {
      const body: unknown = await res.json();
      if (body && typeof body === "object" && "detail" in body) {
        const d = (body as { detail: unknown }).detail;
        detail = typeof d === "string" ? d : JSON.stringify(d);
      }
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  stores: (signal?: AbortSignal) => get<Store[]>("/stores", undefined, signal),
  items: (store: string, signal?: AbortSignal) => get<ItemsResponse>("/items", { store }, signal),
  forecast: (store: string, item: string, signal?: AbortSignal) =>
    get<ForecastResponse>("/forecast", { store, item }, signal),
  recommendations: (store: string, signal?: AbortSignal) =>
    get<RecommendationsResponse>("/recommendations", { store }, signal),
  overview: (store: string, signal?: AbortSignal) => get<OverviewResponse>("/overview", { store }, signal),
  metrics: (signal?: AbortSignal) => get<MetricsResponse>("/metrics", undefined, signal),
  health: (signal?: AbortSignal) => get<HealthResponse>("/health", undefined, signal),
  /** Static mode only: snapshot metadata. */
  snapshot: (signal?: AbortSignal) => get<SnapshotInfo>("/snapshot", undefined, signal),
};
