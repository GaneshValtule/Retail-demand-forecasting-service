import { useMemo } from "react";
import {
  accuracyGain,
  BANDS,
  byDept,
  bySegment,
  coverBuckets,
  driftHealth,
  medianCover,
  orderSummary,
  RANGE_TARGET,
  rangeCoverage,
  riskMix,
  salesSummary,
  storeSeries,
  topAtRisk,
  weeklySeries,
} from "./analytics";
import { Columns, HBars, SegBar } from "./charts/Bars";
import { BAND_COLOR, catColor } from "./charts/colors";
import { Donut } from "./charts/Donut";
import { Gauge } from "./charts/Gauge";
import { SalesChart, toSalesPoint } from "./charts/SalesChart";
import { Sparkline } from "./charts/Sparkline";
import { TrendLines } from "./charts/TrendLines";
import { WeeklyChart } from "./charts/WeeklyChart";
import { Header } from "./components/Header";
import { KpiTile } from "./components/Kpi";
import { Card, Delta, Empty, ErrorBox, HealthTag, ItemCell, Loading, RiskBar } from "./components/ui";
import { useDashboard } from "./data";
import { IS_STATIC } from "./api";
import { daysAgo, fmtCompact, fmtDate, fmtDay, fmtPct, fmtUnits } from "./format";
import { useModalNav } from "./modalNav";
import { ModalHost } from "./modals/ModalHost";
import { categoryName, daysShort, plural } from "./plain";

export default function Dashboard() {
  const d = useDashboard();
  const { stores, store } = d;

  let body;
  if (!store) {
    if (stores.loading) body = <Loading label="Loading stores…" />;
    else if (stores.error) body = <ErrorBox error={stores.error} onRetry={stores.reload} />;
    else body = <Empty title="No stores yet. They appear after the first update." />;
  } else if ((d.items.loading && !d.items.data) || (d.overview.loading && !d.overview.data) || (d.recs.loading && !d.recs.data)) {
    body = <Skeleton />;
  } else if (d.items.error) {
    body = <ErrorBox error={d.items.error} onRetry={d.items.reload} />;
  } else if (d.allRows.length === 0) {
    body = <Empty />;
  } else {
    body = <Board />;
  }

  return (
    <div className="app">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Header />
      <main className="main" id="main">
        {body}
      </main>
      <footer className="foot">
        <p>
          {IS_STATIC
            ? `Public snapshot of ${fmtDay(d.snapshot.data?.data_as_of ?? d.asOf)}, refreshed weekly. Figures come from the M5 Walmart sales data with simulated stock levels.`
            : `Figures as of ${fmtDay(d.asOf)}, refreshed daily. Stock levels are simulated from recorded sales.`}
        </p>
      </footer>
      {store && <ModalHost />}
    </div>
  );
}

function Skeleton() {
  return (
    <div className="grid" aria-busy="true">
      <p className="sr-only" role="status">
        Loading figures…
      </p>
      {Array.from({ length: 6 }, (_, i) => (
        <div key={`k${i}`} className="kpi kpi--skeleton" aria-hidden="true" />
      ))}
      <div className="card card--skeleton c-sales" aria-hidden="true" />
      <div className="card card--skeleton c-risk" aria-hidden="true" />
    </div>
  );
}

function Board() {
  const { rows, cat, overview, metrics, asOf, runDate, leadDays, reviewDays } = useDashboard();
  const nav = useModalNav();
  const metricsData = metrics.data;

  const sales = useMemo(() => salesSummary(rows), [rows]);
  const order = useMemo(() => orderSummary(rows), [rows]);
  const mix = useMemo(() => riskMix(rows), [rows]);
  const cover = useMemo(() => coverBuckets(rows), [rows]);
  const median = useMemo(() => medianCover(rows), [rows]);
  const depts = useMemo(() => byDept(rows), [rows]);
  const segs = useMemo(() => bySegment(rows), [rows]);
  const top = useMemo(() => topAtRisk(rows, 10), [rows]);
  const weeks = useMemo(() => weeklySeries(rows, asOf, runDate), [rows, asOf, runDate]);
  const storePts = useMemo(() => {
    const s = storeSeries(overview.data);
    return { points: s.series.map(toSalesPoint), today: s.today };
  }, [overview.data]);

  const gain = accuracyGain(metricsData);
  const cov = rangeCoverage(metricsData);
  const dh = driftHealth(metricsData);
  const scope = cat ? categoryName(cat) : "All categories";
  const sparkValues = weeks.map((w) => w.units);
  const sparkSplit = weeks.findIndex((w) => w.kind === "expected");
  const under7 = cover.buckets.filter((b) => b.max <= 7).reduce((a, b) => a + b.count, 0);
  const bt = metricsData?.backtest;
  const lastCheck = metricsData?.promotions?.[0];
  const anomalies = metricsData?.anomalies ?? [];
  const alerts = metricsData?.alerts ?? [];
  const trainedAgo = daysAgo(metricsData?.trained_at);

  return (
    <div className="grid">
      {/* ---------- KPI row ---------- */}
      <KpiTile
        label="Expected sales, next 4 weeks"
        value={fmtCompact(sales.next28)}
        unit="units"
        delta={<Delta value={sales.change} suffix="vs last 4 weeks" />}
        visual={
          sparkValues.length > 1 ? (
            <Sparkline
              values={sparkValues}
              split={sparkSplit >= 0 ? sparkSplit : undefined}
              label={`Units per week: 8 weeks sold, then 4 weeks expected. ${weeks.map((w) => fmtUnits(w.units)).join(", ")}`}
            />
          ) : undefined
        }
        caption={`${scope}: forecast total of every item`}
        onOpen={() => nav.open({ view: "sales" })}
      />
      <KpiTile
        label="Items to order today"
        value={fmtUnits(order.lines)}
        unit={plural(order.lines, "item")}
        delta={<span className="kpi__sub">{fmtUnits(order.units)} units in total</span>}
        visual={
          <SegBar
            label={`${fmtUnits(order.lines)} of ${fmtUnits(order.scored)} items need an order`}
            parts={[
              { name: "To order", value: order.lines, color: "var(--accent)" },
              { name: "Enough stock", value: order.scored - order.lines, color: "var(--track)" },
            ]}
          />
        }
        caption={`Covers ${leadDays}-day delivery + ${reviewDays} days to the next order`}
        onOpen={() => nav.open({ view: "order" })}
      />
      <KpiTile
        label="Likely to run out in 7 days"
        value={fmtUnits(mix.likely)}
        unit={plural(mix.likely, "item")}
        delta={<span className="kpi__sub">+{fmtUnits(mix.watch)} to watch</span>}
        visual={
          <SegBar
            label={`${fmtUnits(mix.likely)} likely, ${fmtUnits(mix.watch)} watch, ${fmtUnits(mix.ok)} OK`}
            parts={BANDS.map((b) => ({ name: b.label, value: mix[b.id], color: BAND_COLOR[b.id] }))}
          />
        }
        caption="50%+ chance of selling out; watch = 25–50%"
        tone={mix.likely > 0 ? "alert" : undefined}
        onOpen={() => nav.open({ view: "risk", band: "likely" })}
      />
      <KpiTile
        label="Forecast accuracy"
        value={gain == null ? "—" : fmtPct(Math.abs(gain))}
        unit={gain == null ? undefined : gain >= 0 ? "better" : "worse"}
        delta={<span className="kpi__sub">than repeating last week's sales</span>}
        visual={
          bt?.wrmsse != null && bt.baseline_wrmsse != null ? (
            <span className="minicmp" aria-hidden="true">
              <span className="minicmp__row">
                <span className="minicmp__lbl">Ours</span>
                <span className="minicmp__bar" style={{ width: `${(bt.wrmsse / Math.max(bt.wrmsse, bt.baseline_wrmsse)) * 100}%`, background: "var(--cat-1)" }} />
              </span>
              <span className="minicmp__row">
                <span className="minicmp__lbl">Simple</span>
                <span className="minicmp__bar" style={{ width: `${(bt.baseline_wrmsse / Math.max(bt.wrmsse, bt.baseline_wrmsse)) * 100}%`, background: "var(--cat-2)" }} />
              </span>
            </span>
          ) : undefined
        }
        caption="Less error, tested on the latest 4 weeks"
        onOpen={() => nav.open({ view: "accuracy" })}
      />
      <KpiTile
        label="Forecast range reliability"
        value={fmtPct(cov.value)}
        unit="of days"
        delta={
          <span className="kpi__sub">
            target {fmtPct(RANGE_TARGET)}
            {cov.value != null && Math.abs(cov.value - RANGE_TARGET) <= 0.05 ? " · on target" : cov.value != null ? " · off target" : ""}
          </span>
        }
        visual={<Gauge value={cov.value} target={RANGE_TARGET} size={92} showValue={false} label={`${fmtPct(cov.value)} of days inside the likely range; target 80%`} />}
        caption={`Sales inside the likely range${cov.source === "live" ? ", last 28 days" : cov.source === "backtest" ? ", in testing" : ""}`}
        onOpen={() => nav.open({ view: "accuracy" })}
      />
      <KpiTile
        label="Median days of stock cover"
        value={daysShort(median)}
        unit="days"
        delta={<span className="kpi__sub">{fmtUnits(under7)} items under 7 days</span>}
        visual={
          <SegBar
            label={cover.buckets.map((b) => `${b.label}: ${b.count}`).join(", ")}
            parts={cover.buckets.map((b, i) => ({
              name: b.label,
              value: b.count,
              color: ["var(--seq-5)", "var(--seq-4)", "var(--seq-3)", "var(--seq-2)", "var(--seq-1)"][i],
            }))}
          />
        }
        caption="Stock on hand ÷ expected daily sales"
        onOpen={() => nav.open({ view: "cover" })}
      />

      {/* ---------- Sales ---------- */}
      <Card
        id="sales"
        className="c-sales"
        title={cat ? `${scope} sales, weekly` : "Store sales, last 90 days and next 4 weeks"}
        caption={cat ? "Units per week: 8 weeks sold, 4 weeks expected" : "Units per day, whole store"}
        onOpen={() => nav.open({ view: "sales" })}
      >
        {cat ? (
          <WeeklyChart data={weeks} height={260} ariaLabel={`${scope}: units sold per week for 8 weeks, then expected per week for 4 weeks.`} />
        ) : storePts.points.length === 0 ? (
          <Empty />
        ) : (
          <SalesChart
            data={storePts.points}
            today={storePts.today}
            height={260}
            ariaLabel="Store units sold per day over the last 3 months, with expected sales and likely range for the next 4 weeks."
          />
        )}
      </Card>

      <Card id="risk" className="c-risk" title="Stockout risk mix" caption="Chance of selling out within 7 days" onOpen={() => nav.open({ view: "risk", band: "all" })}>
        <Donut
          data={BANDS.map((b) => ({ id: b.id, label: b.label, value: mix[b.id], color: BAND_COLOR[b.id], note: b.id === "likely" ? "50%+" : b.id === "watch" ? "25–50%" : "under 25%" }))}
          centerValue={fmtCompact(mix.total - mix.unknown)}
          centerLabel="items"
          ariaLabel={`Stockout risk: ${mix.likely} likely, ${mix.watch} watch, ${mix.ok} OK`}
          onOpen={(s) => nav.open({ view: "risk", band: s.id })}
        />
      </Card>

      {/* ---------- Risk table + departments ---------- */}
      <Card
        id="top"
        className="c-top"
        title="Top 10 items most likely to run out"
        caption="Click a row for the item's forecast and order"
        onOpen={() => nav.open({ view: "risk", band: "likely" })}
        openLabel="All likely"
      >
        {top.length === 0 ? (
          <p className="muted">No stockout scores yet.</p>
        ) : (
          <div className="dt__scroll">
            <table className="table table--compact">
              <caption className="sr-only">Top 10 items by chance of running out within 7 days</caption>
              <thead>
                <tr>
                  <th scope="col">SKU</th>
                  <th scope="col" className="num">
                    Chance, 7 days
                  </th>
                  <th scope="col" className="num">
                    On hand
                  </th>
                  <th scope="col" className="num">
                    Cover, days
                  </th>
                  <th scope="col" className="num">
                    Order qty
                  </th>
                </tr>
              </thead>
              <tbody>
                {top.map((r) => (
                  <tr
                    key={r.id}
                    className="row--open"
                    onClick={(e) => {
                      if (!(e.target as HTMLElement).closest("button")) nav.open({ view: "sku", id: r.id });
                    }}
                  >
                    <td>
                      <ItemCell sku={r.id} sub={r.sub} onOpen={() => nav.open({ view: "sku", id: r.id })} />
                    </td>
                    <td className="num">
                      <RiskBar prob={r.riskProb} flag={r.ruleFlag} />
                    </td>
                    <td className="num">{fmtUnits(r.onHand)}</td>
                    <td className="num">{daysShort(r.daysLeft)}</td>
                    <td className="num qty">{fmtUnits(r.order)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Card
        id="dept-sales"
        className="c-dept"
        title="Expected sales by department"
        caption="Units, next 4 weeks"
        onOpen={() => nav.open(cat ? { view: "cat", id: cat } : { view: "sales" })}
      >
        <HBars
          data={depts.map((x) => ({
            id: x.id,
            label: x.label,
            value: x.expected28,
            valueText: fmtCompact(x.expected28),
            color: catColor(x.catId),
            describe: x.change != null ? `${Math.round(x.change * 100)}% vs last 4 weeks` : undefined,
          }))}
          onOpen={(b) => nav.open({ view: "dept", id: b.id })}
        />
        <CatLegend />
      </Card>

      <Card id="dept-order" className="c-dept" title="Units to order by department" caption="Today's order sheet" onOpen={() => nav.open({ view: "order" })}>
        <HBars
          data={depts.map((x) => ({
            id: x.id,
            label: x.label,
            value: x.orderUnits,
            valueText: fmtCompact(x.orderUnits),
            note: `${fmtUnits(x.orderLines)} ${plural(x.orderLines, "line")}`,
            color: catColor(x.catId),
          }))}
          onOpen={(b) => nav.open({ view: "dept", id: b.id })}
        />
        <CatLegend />
      </Card>

      {/* ---------- Cover, segments, error ---------- */}
      <Card id="cover" className="c-third" title="Days of stock cover" caption="Items by how long their stock lasts" onOpen={() => nav.open({ view: "cover" })}>
        <Columns
          data={cover.buckets.map((b) => ({ id: b.id, label: b.label, value: b.count, valueText: fmtUnits(b.count), describe: "items" }))}
          onOpen={(b) => nav.open({ view: "cover", band: b.id })}
          footer={
            cover.noSales > 0 ? (
              <button type="button" className="linkish small" onClick={() => nav.open({ view: "cover", band: "none" })}>
                + {fmtUnits(cover.noSales)} {plural(cover.noSales, "item")} with no sales expected
              </button>
            ) : undefined
          }
        />
      </Card>

      <Card id="segments" className="c-third" title="Demand patterns" caption="Items grouped by how they sell" onOpen={segs[0] ? () => nav.open({ view: "segment", id: segs[0].id }) : undefined}>
        {segs.length === 0 ? (
          <p className="muted">Items have not been grouped yet.</p>
        ) : (
          <HBars
            labelWidth="10.5rem"
            data={segs.map((s) => ({
              id: s.id,
              label: s.label,
              value: s.items,
              valueText: fmtUnits(s.items),
              note: `${fmtCompact(s.expected28)} units expected · ${fmtUnits(s.likely)} likely short`,
              describe: "items",
            }))}
            onOpen={(b) => nav.open({ view: "segment", id: b.id })}
          />
        )}
      </Card>

      <Card id="error" className="c-third" title="Forecast error over time" caption="Typical daily miss per item; lower is better" onOpen={() => nav.open({ view: "accuracy" })}>
        {(metricsData?.history.length ?? 0) === 0 ? (
          <p className="muted">No live checks yet.</p>
        ) : (
          <TrendLines
            data={metricsData!.history}
            height={190}
            series={[
              { key: "wape_7d", label: "Last 7 days", color: "var(--cat-1)" },
              { key: "wape_28d", label: "Last 28 days", color: "var(--cat-2)" },
            ]}
            ariaLabel="Live forecast error over time, 7-day and 28-day windows"
          />
        )}
      </Card>

      {/* ---------- Model health ---------- */}
      <Card id="health" className="c-full" title="Model health" caption="Checks that run every day and every week">
        <ul className="health-tiles">
          <li>
            <button type="button" className="htile" onClick={() => nav.open({ view: "health" })}>
              <span className="htile__label">Incoming data</span>
              <HealthTag health={dh} text={dh === "ok" ? "Normal" : dh === "watch" ? "Some change" : dh === "act" ? "Shifted" : "Not checked"} />
              <span className="htile__note">Sales and prices vs training</span>
            </button>
          </li>
          <li>
            <button type="button" className="htile" onClick={() => nav.open({ view: "health" })}>
              <span className="htile__label">Unusual days flagged</span>
              <span className="htile__value">{fmtUnits(anomalies.length)}</span>
              <span className="htile__note">Last 30 days, left out of training</span>
            </button>
          </li>
          <li>
            <button type="button" className="htile" onClick={() => nav.open({ view: "health" })}>
              <span className="htile__label">Warnings</span>
              <HealthTag
                health={alerts.some((a) => a.level === "critical") ? "act" : alerts.length ? "watch" : "ok"}
                text={alerts.length ? `${alerts.length} ${plural(alerts.length, "warning")}` : "None"}
              />
              <span className="htile__note">{alerts[0]?.message ?? "Forecasts are up to date"}</span>
            </button>
          </li>
          <li>
            <button type="button" className="htile" onClick={() => nav.open({ view: "accuracy" })}>
              <span className="htile__label">Live model</span>
              <span className="htile__value mono">{metricsData?.model_version ?? "—"}</span>
              <span className="htile__note">
                Trained {fmtDate(metricsData?.trained_at)}
                {trainedAgo != null ? ` (${trainedAgo} ${plural(trainedAgo, "day")} ago)` : ""}
              </span>
            </button>
          </li>
          <li>
            <button type="button" className="htile" onClick={() => nav.open({ view: "accuracy" })}>
              <span className="htile__label">Last weekly check</span>
              <HealthTag health={lastCheck ? "ok" : "none"} text={!lastCheck ? "Not run yet" : lastCheck.promoted ? "New version better" : "Kept current"} />
              <span className="htile__note">{lastCheck ? fmtDate(lastCheck.created_at) : "Runs weekly"}</span>
            </button>
          </li>
          <li>
            <button type="button" className="htile" onClick={() => nav.open({ view: "stockout" })}>
              <span className="htile__label">Stockout warnings</span>
              <span className="htile__value">{metricsData?.risk?.recall_top50 != null ? fmtPct(metricsData.risk.recall_top50) : "—"}</span>
              <span className="htile__note">of run-outs caught in the top 50 flagged</span>
            </button>
          </li>
        </ul>
      </Card>
    </div>
  );
}

function CatLegend() {
  const { cat } = useDashboard();
  const cats = cat ? [cat] : ["FOODS", "HOBBIES", "HOUSEHOLD"];
  return (
    <ul className="legend legend--foot" aria-hidden="true">
      {cats.map((c) => (
        <li key={c}>
          <span className="key key--box" style={{ background: catColor(c) }} /> {categoryName(c)}
        </li>
      ))}
    </ul>
  );
}
