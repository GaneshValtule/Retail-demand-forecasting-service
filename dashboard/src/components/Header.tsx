import { useEffect, useState } from "react";
import { IS_STATIC } from "../api";
import { CATEGORIES } from "../analytics";
import { useDashboard } from "../data";
import { fmtDate, fmtUnits } from "../format";
import { useModalNav } from "../modalNav";
import { stateName } from "../plain";

type Theme = "light" | "dark";

function readTheme(): Theme | null {
  try {
    const t = localStorage.getItem("rf-theme-v2");
    return t === "light" || t === "dark" ? t : null;
  } catch {
    return null;
  }
}

function useTheme(): [Theme, () => void] {
  // Light is the default; the OS dark-mode setting is ignored unless the viewer toggles.
  const [theme, setTheme] = useState<Theme>(() => readTheme() ?? "light");
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("rf-theme-v2", next);
    } catch {
      /* private mode: the choice lasts for this page only */
    }
  };
  return [theme, toggle];
}

export function Header() {
  const { store, setStore, stores, cat, setCat, asOf, snapshot, allRows, metrics } = useDashboard();
  const nav = useModalNav();
  const [theme, toggleTheme] = useTheme();
  const info = (stores.data ?? []).find((s) => s.store_id === store);
  const snapAsOf = snapshot.data?.data_as_of ?? asOf;
  const asOfText = IS_STATIC
    ? snapAsOf
      ? `Snapshot of ${fmtDate(snapAsOf)} · updated weekly`
      : "Snapshot · updated weekly"
    : asOf
      ? `Data as of ${fmtDate(asOf)}`
      : "No data yet";
  const critical = (metrics.data?.alerts ?? []).find((a) => a.level === "critical");

  return (
    <>
      <header className="topbar">
        <div className="topbar__inner">
          <div className="brand">
            <svg className="brand__mark" width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">
              <rect x="2" y="13" width="5" height="11" rx="1.5" fill="currentColor" opacity="0.55" />
              <rect x="10.5" y="8" width="5" height="16" rx="1.5" fill="currentColor" opacity="0.75" />
              <rect x="19" y="2" width="5" height="22" rx="1.5" fill="var(--accent-on-dark)" />
            </svg>
            <h1 className="brand__title">Retail Demand Forecast</h1>
          </div>

          <div className="topbar__store">
            <label htmlFor="store-select">Store</label>
            <select id="store-select" value={store ?? ""} onChange={(e) => setStore(e.target.value)} disabled={(stores.data?.length ?? 0) < 2}>
              {store && !(stores.data ?? []).some((s) => s.store_id === store) && <option value={store}>{store}</option>}
              {(stores.data ?? []).map((s) => (
                <option key={s.store_id} value={s.store_id}>
                  {s.store_id} · {stateName(s.state_id)}
                </option>
              ))}
            </select>
          </div>

          <p className="topbar__asof">{asOfText}</p>

          <div className="topbar__actions">
            <button type="button" className="btn btn--on-dark" onClick={() => nav.open({ view: "how" })}>
              How it works
            </button>
            <button
              type="button"
              className="btn btn--on-dark btn--icon"
              onClick={toggleTheme}
              aria-pressed={theme === "dark"}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              <span className="sr-only">Dark mode</span>
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                {theme === "dark" ? (
                  <g fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
                    <circle cx="8" cy="8" r="3" />
                    <path d="M8 1v1.6M8 13.4V15M1 8h1.6M13.4 8H15M3 3l1.1 1.1M11.9 11.9 13 13M3 13l1.1-1.1M11.9 4.1 13 3" />
                  </g>
                ) : (
                  <path d="M13.5 9.8A5.8 5.8 0 0 1 6.2 2.5a5.8 5.8 0 1 0 7.3 7.3Z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
                )}
              </svg>
            </button>
          </div>
        </div>
      </header>

      <div className="filterbar">
        <div className="chips" role="group" aria-label="Filter the page by category">
          {CATEGORIES.map((c) => (
            <button key={c.id || "all"} type="button" className="chip" aria-pressed={cat === c.id} onClick={() => setCat(c.id)}>
              {c.label}
            </button>
          ))}
        </div>
        <p className="filterbar__meta">
          {info ? `Store ${info.store_id}, ${stateName(info.state_id)} · ` : ""}
          {fmtUnits(allRows.length)} items
          {cat ? ` · showing ${CATEGORIES.find((c) => c.id === cat)?.label}` : ""}
        </p>
        {critical && (
          <p className="banner" role="alert">
            <span aria-hidden="true">✕</span> Forecast warning: {critical.message}{" "}
            <button type="button" className="linkish" onClick={() => nav.open({ view: "health" })}>
              Data health
            </button>
          </p>
        )}
      </div>
    </>
  );
}
