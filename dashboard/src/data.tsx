// Loads everything the one-page dashboard needs for the selected store and shares it with the modals.
import { createContext, useCallback, useContext, useEffect, useMemo, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import {
  api,
  IS_STATIC,
  type ItemsResponse,
  type MetricsResponse,
  type OverviewResponse,
  type RecommendationsResponse,
  type SnapshotInfo,
  type Store,
} from "./api";
import { filterByCat, parseCat, storeSeries, type CatFilter } from "./analytics";
import { useApi, useStore, type ApiState } from "./hooks";
import { buildRows, type ProductRow } from "./plain";

export interface DashboardData {
  store: string | null;
  setStore: (s: string) => void;
  cat: CatFilter;
  setCat: (c: CatFilter) => void;
  stores: ApiState<Store[]>;
  overview: ApiState<OverviewResponse>;
  items: ApiState<ItemsResponse>;
  recs: ApiState<RecommendationsResponse>;
  metrics: ApiState<MetricsResponse>;
  snapshot: ApiState<SnapshotInfo>;
  /** Every item of the store (items joined with recommendations). */
  allRows: ProductRow[];
  /** allRows narrowed by the category chips. */
  rows: ProductRow[];
  /** Latest date with actual sales ("today" on the charts). */
  asOf: string | null;
  /** Date of the forecast run. */
  runDate: string | null;
  leadDays: number;
  reviewDays: number;
}

const Ctx = createContext<DashboardData | null>(null);

export function useDashboard(): DashboardData {
  const v = useContext(Ctx);
  if (!v) throw new Error("useDashboard outside DashboardProvider");
  return v;
}

export function DashboardProvider({ children }: { children: ReactNode }) {
  const [store, setStore] = useStore();
  const [params, setParams] = useSearchParams();
  const stores = useApi((s) => api.stores(s), []);
  const has = !!store;
  const overview = useApi((s) => api.overview(store!, s), [store], has);
  const items = useApi((s) => api.items(store!, s), [store], has);
  const recs = useApi((s) => api.recommendations(store!, s), [store], has);
  const metrics = useApi((s) => api.metrics(s), []);
  const snapshot = useApi((s) => api.snapshot(s), [], IS_STATIC);

  // First visit without ?store=: pick the first store, without adding a history entry.
  useEffect(() => {
    if (!store && stores.data && stores.data.length > 0) {
      const first = stores.data[0].store_id;
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set("store", first);
          return next;
        },
        { replace: true, state: window.history.state?.usr },
      );
    }
  }, [store, stores.data, setParams]);

  const cat = parseCat(params.get("cat"));
  const setCat = useCallback(
    (c: CatFilter) =>
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (c) next.set("cat", c);
          else next.delete("cat");
          return next;
        },
        { replace: true },
      ),
    [setParams],
  );

  const allRows = useMemo(() => buildRows(items.data?.items, recs.data?.items), [items.data, recs.data]);
  const rows = useMemo(() => filterByCat(allRows, cat), [allRows, cat]);
  const asOf = useMemo(() => storeSeries(overview.data).today, [overview.data]) ?? overview.data?.run_date ?? null;

  const value: DashboardData = {
    store,
    setStore,
    cat,
    setCat,
    stores,
    overview,
    items,
    recs,
    metrics,
    snapshot,
    allRows,
    rows,
    asOf,
    runDate: recs.data?.run_date ?? items.data?.run_date ?? overview.data?.run_date ?? null,
    leadDays: recs.data?.lead_time_days ?? 3,
    reviewDays: recs.data?.review_days ?? 7,
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
