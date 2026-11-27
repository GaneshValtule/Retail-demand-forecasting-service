import { useEffect, useMemo } from "react";
import { Link, NavLink, Outlet, useLocation, useOutletContext, useSearchParams } from "react-router-dom";
import {
  api,
  IS_STATIC,
  type ItemsResponse,
  type MetricsResponse,
  type OverviewResponse,
  type RecommendationsResponse,
} from "../api";
import { fmtDate, fmtDay } from "../format";
import { useApi, useStore, type ApiState } from "../hooks";
import { buildRows, stateName, type ProductRow } from "../plain";
import { Empty, ErrorBox, Loading } from "./ui";

const NAV = [
  { to: "/", label: "Today", end: true },
  { to: "/order", label: "Order sheet", end: false },
  { to: "/products", label: "Products", end: false },
  { to: "/reliability", label: "Forecast check", end: false },
];

export interface StoreData {
  store: string;
  /** "?store=CA_1", for building links. */
  search: string;
  overview: ApiState<OverviewResponse>;
  items: ApiState<ItemsResponse>;
  recs: ApiState<RecommendationsResponse>;
  metrics: ApiState<MetricsResponse>;
  rows: ProductRow[];
}

export const useStoreData = () => useOutletContext<StoreData>();

export function Layout() {
  const [store, setStore] = useStore();
  const [, setParams] = useSearchParams();
  const location = useLocation();
  const stores = useApi((s) => api.stores(s), []);
  const has = !!store;
  const overview = useApi((s) => api.overview(store!, s), [store], has);
  const items = useApi((s) => api.items(store!, s), [store], has);
  const recs = useApi((s) => api.recommendations(store!, s), [store], has);
  const metrics = useApi((s) => api.metrics(s), []);
  // Static builds read snapshot.json for the "Snapshot of ..." line.
  const snapshot = useApi((s) => api.snapshot(s), [], IS_STATIC);

  useEffect(() => {
    if (!store && stores.data && stores.data.length > 0) {
      const first = stores.data[0].store_id;
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set("store", first);
          return next;
        },
        { replace: true },
      );
    }
  }, [store, stores.data, setParams]);

  const rows = useMemo(() => buildRows(items.data?.items, recs.data?.items), [items.data, recs.data]);
  const search = store ? `?store=${encodeURIComponent(store)}` : "";
  const asOf = overview.data?.run_date ?? items.data?.run_date ?? null;
  const snapAsOf = snapshot.data?.data_as_of ?? asOf;
  const critical = (metrics.data?.alerts ?? []).some((a) => a.level === "critical");
  const onReliability = location.pathname.startsWith("/reliability");

  let body;
  if (store) {
    const ctx: StoreData = { store, search, overview, items, recs, metrics, rows };
    body = <Outlet context={ctx} />;
  } else if (stores.loading) {
    body = <Loading label="Loading stores…" />;
  } else if (stores.error) {
    body = <ErrorBox error={stores.error} onRetry={stores.reload} />;
  } else {
    body = <Empty title="No stores yet. They appear after the first daily update." />;
  }

  const storeInfo = (stores.data ?? []).find((s) => s.store_id === store);

  return (
    <div className="app">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="mast">
        <div className="mast__row">
          <Link className="mast__name" to={{ pathname: "/", search }}>
            Store {store ?? "—"}
            {storeInfo && <span className="mast__state">{stateName(storeInfo.state_id)}</span>}
          </Link>
          <p className="mast__week">{asOf ? `Week of ${fmtDay(asOf)}` : "No figures yet"}</p>
          <div className="mast__right">
            {(stores.data?.length ?? 0) > 1 && (
              <label className="store">
                <span className="sr-only">Switch store</span>
                <select value={store ?? ""} onChange={(e) => setStore(e.target.value)}>
                  {store && !(stores.data ?? []).some((s) => s.store_id === store) && <option value={store}>{store}</option>}
                  {(stores.data ?? []).map((s) => (
                    <option key={s.store_id} value={s.store_id}>
                      {s.store_id}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <span className="mast__asof">
              {IS_STATIC
                ? snapAsOf
                  ? `Snapshot of ${fmtDate(snapAsOf)} · updated daily`
                  : "Snapshot · updated daily"
                : asOf
                  ? `Data to ${fmtDate(asOf)}`
                  : ""}
            </span>
          </div>
        </div>
        <nav className="nav" aria-label="Main">
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={{ pathname: n.to, search }}
              end={n.end}
              className={({ isActive }) => `nav__link${isActive ? " nav__link--active" : ""}`}
            >
              {n.label}
            </NavLink>
          ))}
        </nav>
      </header>
      <main className="main" id="main">
        {critical && !onReliability && (
          <p className="banner" role="alert">
            Forecast warning raised. Check order quantities before sending.{" "}
            <Link to={{ pathname: "/reliability", search }}>Forecast check</Link>
          </p>
        )}
        {body}
      </main>
      <footer className="foot">
        <p>
          {IS_STATIC
            ? `Snapshot of ${snapAsOf ? fmtDay(snapAsOf) : "the latest data"}, published daily.`
            : asOf
              ? `Figures as of ${fmtDay(asOf)}, refreshed daily.`
              : "Figures refresh daily."}{" "}
          Questions → inventory team.
        </p>
        <NavLink to={{ pathname: "/how-it-works", search }} className="foot__link">
          How the figures are worked out
        </NavLink>
      </footer>
    </div>
  );
}
