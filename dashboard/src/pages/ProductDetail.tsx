import { useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import { api, ApiError } from "../api";
import { useStoreData } from "../components/Layout";
import { SalesChart, toSalesPoint } from "../components/SalesChart";
import { Big, Empty, ErrorBox, Lead, Loading, Note, PageHead, RISK_FOOTNOTE, Section } from "../components/ui";
import { fmtUnits } from "../format";
import { useApi, useDocumentTitle } from "../hooks";
import { coverText, daysOfStock, productLabel, riskNote, riskOf, segmentName, type Tone } from "../plain";

const HISTORY_DAYS = 90;

export default function ProductDetail() {
  const { itemId = "" } = useParams();
  const { store, search, rows, recs } = useStoreData();
  const row = rows.find((r) => r.id === itemId);
  const label = productLabel(itemId, row?.category, row?.dept);
  const name = label.sku;
  useDocumentTitle(name);
  const fc = useApi((s) => api.forecast(store, itemId, s), [store, itemId], !!itemId);

  const view = useMemo(() => {
    const d = fc.data;
    if (!d) return null;
    const hist = d.history.slice(-HISTORY_DAYS);
    const week = d.forecast.slice(0, 7);
    const avg = (k: "q10" | "q50" | "q90") => (week.length ? week.reduce((a, f) => a + f[k], 0) / week.length : null);
    return {
      points: [
        ...hist.map((h) => toSalesPoint({ date: h.date, actual: h.sales })),
        ...d.forecast.map((f) => toSalesPoint({ date: f.date, q10: f.q10, q50: f.q50, q90: f.q90 })),
      ],
      today: hist.length ? hist[hist.length - 1].date : null,
      exp: avg("q50"),
      low: avg("q10"),
      high: avg("q90"),
      total28: d.forecast.length ? d.forecast.reduce((a, f) => a + f.q50, 0) : null,
    };
  }, [fc.data]);

  const back = (
    <Link className="back no-print" to={`/products${search}`}>
      All products
    </Link>
  );

  if (fc.loading && !fc.data) return <Loading />;
  if (fc.error) {
    return (
      <div className="page">
        {back}
        {fc.error instanceof ApiError && fc.error.status === 404 ? (
          <Empty title={`${name} isn't stocked in store ${store}.`} />
        ) : (
          <ErrorBox error={fc.error} onRetry={fc.reload} />
        )}
      </div>
    );
  }
  const d = fc.data;
  if (!d || !view) return <Empty />;

  const rec = d.recommendation;
  const risk = riskOf(rec?.stockout_prob, rec?.stockout_flag);
  const onHand = rec?.on_hand ?? row?.onHand ?? null;
  const days = daysOfStock(onHand, row?.expected28 ?? view.total28);
  const order = rec?.order_qty ?? null;
  const busyDays = (recs.data?.lead_time_days ?? 3) + (recs.data?.review_days ?? 7);
  const segment = segmentName(d.segment) ?? row?.segment ?? null;
  const perDay = (v: number) => (v < 0.5 ? "<1" : fmtUnits(v));

  const lines: { text: string; tone?: Tone }[] = [];
  if (view.exp != null && view.low != null && view.high != null) {
    const range = Math.round(view.high) > Math.round(view.low) ? ` (range ${fmtUnits(view.low)}–${fmtUnits(view.high)})` : "";
    lines.push({ text: `Next week: ~${perDay(view.exp)} a day${range}.` });
  } else {
    lines.push({ text: "No forecast for this item yet." });
  }
  if (onHand != null) lines.push({ text: `${fmtUnits(onHand)} on hand, ${coverText(days)}.` });
  const note = riskNote(risk);
  if (note) lines.push({ text: `${note}.`, tone: risk.tone });

  return (
    <div className="page">
      {back}
      <PageHead title={<span className="sku">{d.item_id}</span>} dateline={label.sub} />
      <Lead lines={lines} />

      <div className="split">
      <Section label="Daily sales">
        {view.points.length === 0 ? (
          <Empty />
        ) : (
          <SalesChart
            data={view.points}
            today={view.today}
            ariaLabel={`${name}: units sold per day over the last 3 months, with expected sales and range for the next 4 weeks.`}
          />
        )}
        <Note>Last 90 days and next 28. The shaded range shows where 8 in 10 days fell in testing.</Note>
      </Section>

      <div className="split__side">
      <Section label="Running out">
        {rec?.stockout_prob != null ? (
          <>
            <p className="big-caption">Chance of running out in the next 7 days</p>
            <Big value={<span className={rec.stockout_prob >= 0.5 ? "word--red" : rec.stockout_prob >= 0.25 ? "word--amber" : undefined}>{`${Math.round(rec.stockout_prob * 100)}%`}</span>} />
            <p>
              {rec.stockout_prob >= 0.5
                ? "Likely to run out before stock is replenished unless an order goes in."
                : rec.stockout_prob >= 0.25
                  ? "Could run out; worth a look before the order goes in."
                  : "Unlikely to run out in the next week."}
            </p>
          </>
        ) : (
          <p>No stockout chance for this item yet.</p>
        )}
        {rec && (
          <p className="compare">
            Simple stock check:{" "}
            {rec.stockout_flag ? <span className="word--red">at risk</span> : "OK"}
          </p>
        )}
        {rec?.stockout_prob != null && <Note>{RISK_FOOTNOTE}</Note>}
      </Section>

      <Section label="Order today">
        {order == null ? (
          <p>No order suggestion yet.</p>
        ) : (
          <>
            <Big value={fmtUnits(order)} unit={order === 1 ? "unit" : "units"} />
            {rec && (
              <dl className="facts">
                <div>
                  <dt>On hand</dt>
                  <dd>{fmtUnits(rec.on_hand)}</dd>
                </div>
                <div>
                  <dt>On order</dt>
                  <dd>{fmtUnits(rec.on_order)}</dd>
                </div>
                <div>
                  <dt>Busy {busyDays} days</dt>
                  <dd>{fmtUnits(rec.demand_q90)}</dd>
                </div>
              </dl>
            )}
            <Note>
              Busy {busyDays}-day sales, less on hand and on order, rounded up.
            </Note>
          </>
        )}
      </Section>

      </div>
      </div>

      <Section label="Details">
        <dl className="facts">
          <div>
            <dt>Category</dt>
            <dd>{label.category}</dd>
          </div>
          <div>
            <dt>Dept</dt>
            <dd>{label.dept || "—"}</dd>
          </div>
          <div>
            <dt>Sales pattern</dt>
            <dd>{segment ?? "Not grouped yet"}</dd>
          </div>
          <div>
            <dt>Next 4 weeks</dt>
            <dd>{fmtUnits(row?.expected28 ?? view.total28)} units</dd>
          </div>
        </dl>
      </Section>
    </div>
  );
}
