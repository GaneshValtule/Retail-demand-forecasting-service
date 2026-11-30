import { useMemo } from "react";
import type { Anomaly, DriftRow } from "../api";
import { driftHealth, psiStatus } from "../analytics";
import { DataTable, type Column } from "../components/DataTable";
import { Modal } from "../components/Modal";
import { Empty, ErrorBox, HealthTag, Loading, Stat, Term } from "../components/ui";
import { useDashboard } from "../data";
import { fmtDate, fmtNum, fmtUnits } from "../format";
import { useModalNav } from "../modalNav";
import { plural, productLabel } from "../plain";

const FEATURE_NAMES: Record<string, string> = {
  sales: "Daily sales",
  price: "Prices",
  sell_price: "Prices",
};

const driftColumns: Column<DriftRow>[] = [
  { key: "feature", header: "What is checked", sort: (r) => r.feature, render: (r) => FEATURE_NAMES[r.feature] ?? r.feature, csv: (r) => r.feature },
  {
    key: "status",
    header: "Status",
    sort: (r) => r.psi,
    render: (r) => {
      const s = psiStatus(r.psi);
      return <HealthTag health={s.health} text={s.label} />;
    },
    csv: (r) => psiStatus(r.psi).label,
  },
  { key: "psi", header: "PSI", numeric: true, sort: (r) => r.psi, render: (r) => fmtNum(r.psi, 4), csv: (r) => r.psi },
  { key: "date", header: "Checked", sort: (r) => r.date, render: (r) => fmtDate(r.date), csv: (r) => r.date },
];

/** Incoming-data checks: drift per feature, unusual days (anomalies) and system warnings. */
export function DataHealthModal() {
  const { metrics, allRows } = useDashboard();
  const nav = useModalNav();
  const m = metrics.data;
  const known = useMemo(() => new Set(allRows.map((r) => r.id)), [allRows]);

  const anomalyColumns = useMemo<Column<Anomaly>[]>(
    () => [
      { key: "date", header: "Date", sort: (a) => a.date, render: (a) => fmtDate(a.date), csv: (a) => a.date },
      {
        key: "what",
        header: "Item",
        sort: (a) => a.item_id ?? "",
        render: (a) =>
          a.item_id ? (
            known.has(a.item_id) ? (
              <button type="button" className="item item--link" onClick={() => nav.open({ view: "sku", id: a.item_id! })}>
                <span className="item__name">{a.item_id}</span>
                <span className="item__sub">{productLabel(a.item_id).sub}</span>
              </button>
            ) : (
              <span className="item">
                <span className="item__name">{a.item_id}</span>
                <span className="item__sub">store {a.store_id}</span>
              </span>
            )
          ) : (
            `Whole store ${a.store_id}`
          ),
        csv: (a) => a.item_id ?? `store-day ${a.store_id}`,
      },
      { key: "sales", header: "Sold", numeric: true, sort: (a) => a.sales, render: (a) => fmtUnits(a.sales), csv: (a) => a.sales },
      { key: "expected", header: "Normal level", numeric: true, sort: (a) => a.expected, render: (a) => fmtUnits(a.expected), csv: (a) => a.expected },
      { key: "score", header: "Unusualness score", numeric: true, sort: (a) => a.score, render: (a) => fmtNum(a.score, 2), csv: (a) => a.score },
    ],
    [known, nav],
  );

  let body;
  if (metrics.loading && !m) body = <Loading />;
  else if (metrics.error) body = <ErrorBox error={metrics.error} onRetry={metrics.reload} />;
  else if (!m) body = <Empty title="No data checks have run yet." />;
  else {
    const dh = driftHealth(m);
    const anomalies = m.anomalies ?? [];
    const storeDays = anomalies.filter((a) => a.kind === "store_day").length;
    body = (
      <div className="mgrid">
        <div className="stats stats--4 span-12">
          <Stat
            label="Incoming data"
            value={<HealthTag health={dh} text={dh === "ok" ? "Normal" : dh === "watch" ? "Some change" : dh === "act" ? "Shifted" : "Not checked"} />}
            note="sales and prices vs the training period"
          />
          <Stat label="Unusual item-days" value={fmtUnits(anomalies.length - storeDays)} note="last 30 days" />
          <Stat label="Unusual whole-store days" value={fmtUnits(storeDays)} note="last 30 days" />
          <Stat
            label="System warnings"
            value={fmtUnits(m.alerts.length)}
            note={m.alerts.some((a) => a.level === "critical") ? "includes critical" : m.alerts.length ? "warnings only" : "none"}
          />
        </div>

        <section className="panel span-12">
          <h3 className="panel__title">Warnings</h3>
          {m.alerts.length === 0 ? (
            <p className="muted">No warnings.</p>
          ) : (
            <ul className="checks">
              {m.alerts.map((a, i) => (
                <li key={i}>
                  <HealthTag health={a.level === "critical" ? "act" : "watch"} text={a.level === "critical" ? "Critical" : "Warning"} />
                  <span>{a.message}</span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel span-12">
          <h3 className="panel__title">Has buying behaviour shifted?</h3>
          <DataTable rows={m.drift} columns={driftColumns} rowKey={(r) => r.feature} caption="Data drift per feature" printable={false} empty="No drift checks yet." />
          <Term name="PSI (population stability index)">
            How far this week's values have moved from the training period. Under 0.1 is stable, 0.1–0.25 some change,
            over 0.25 a major shift.
          </Term>
        </section>

        <section className="panel span-12">
          <h3 className="panel__title">Unusual days, last 30 days</h3>
          <DataTable
            rows={anomalies}
            columns={anomalyColumns}
            rowKey={(a) => `${a.date}-${a.store_id}-${a.item_id ?? "store"}`}
            caption="Unusual days flagged"
            initialSort={{ key: "date", dir: "desc" }}
            searchText={(a) => `${a.item_id ?? "store"} ${a.date}`}
            searchLabel="Find an item or date"
            csvName="unusual-days.csv"
            pageSize={25}
            empty="No unusual days flagged."
          />
          <p className="note">
            {fmtUnits(anomalies.length)} {plural(anomalies.length, "day")} flagged (newest first, at most 100). Flagged days
            are left out of training so a one-off spike doesn't skew the forecast.
          </p>
          <Term name="Isolation Forest">The method that scores how unusual a day is; higher scores are more unusual.</Term>
        </section>
      </div>
    );
  }

  return (
    <Modal title="Data health" subtitle="Checks on the sales data feeding the forecast" onClose={nav.close}>
      {body}
    </Modal>
  );
}
