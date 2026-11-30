import { useMemo } from "react";
import { api, ApiError } from "../api";
import { SalesChart, toSalesPoint } from "../charts/SalesChart";
import { HBars } from "../charts/Bars";
import { Modal } from "../components/Modal";
import { BandTag, bandOfProb, Empty, ErrorBox, Loading, Stat } from "../components/ui";
import { useDashboard } from "../data";
import { addDays, fmtDate, fmtPct, fmtUnits } from "../format";
import { useApi } from "../hooks";
import { coverText, daysOfStock, daysShort, productLabel, segmentName } from "../plain";
import { useModalNav } from "../modalNav";

const HISTORY_DAYS = 90;

export function SkuModal({ id }: { id: string }) {
  const { store, allRows, leadDays, reviewDays, asOf } = useDashboard();
  const nav = useModalNav();
  const row = allRows.find((r) => r.id === id);
  const label = productLabel(id, row?.catId, row?.deptId);
  const fc = useApi((s) => api.forecast(store!, id, s), [store, id], !!store && !!id);

  const view = useMemo(() => {
    const d = fc.data;
    if (!d) return null;
    const hist = d.history.slice(-HISTORY_DAYS);
    return {
      points: [
        ...hist.map((h) => toSalesPoint({ date: h.date, actual: h.sales })),
        ...d.forecast.map((f) => toSalesPoint({ date: f.date, q10: f.q10, q50: f.q50, q90: f.q90 })),
      ],
      today: hist.length ? hist[hist.length - 1].date : null,
      total28: d.forecast.length ? d.forecast.reduce((a, f) => a + f.q50, 0) : null,
      week: d.forecast.slice(0, 7),
    };
  }, [fc.data]);

  const busyDays = leadDays + reviewDays;
  const title = <span className="sku">{id}</span>;
  const sub = [label.sub, segmentName(fc.data?.segment) ?? row?.segment].filter(Boolean).join(" · ");

  let body;
  if (fc.loading && !fc.data) body = <Loading />;
  else if (fc.error) {
    body =
      fc.error instanceof ApiError && fc.error.status === 404 ? (
        <Empty title={`${id} isn't stocked in store ${store}, or has no forecast yet.`} />
      ) : (
        <ErrorBox error={fc.error} onRetry={fc.reload} />
      );
  } else if (!fc.data || !view) body = <Empty />;
  else {
    const d = fc.data;
    const rec = d.recommendation;
    const prob = rec?.stockout_prob ?? row?.riskProb ?? null;
    const flag = rec?.stockout_flag ?? row?.ruleFlag ?? null;
    const onHand = rec?.on_hand ?? row?.onHand ?? null;
    const onOrder = rec?.on_order ?? row?.onOrder ?? 0;
    const expected28 = row?.expected28 ?? view.total28;
    const days = daysOfStock(onHand, expected28);
    const busy = rec?.demand_q90 ?? null;
    const order = rec?.order_qty ?? null;
    const raw = busy != null && onHand != null ? busy - onHand - (onOrder ?? 0) : null;
    const trend = row?.trend ?? [];
    const delivery = asOf ? addDays(asOf, leadDays) : null;

    body = (
      <div className="mgrid">
        <div className="stats stats--6 span-12">
          <Stat
            label="Chance of running out, 7 days"
            value={prob == null ? "—" : fmtPct(prob)}
            note={prob == null ? "Not scored yet" : <BandTag band={bandOfProb(prob)} />}
          />
          <Stat
            label="Simple stock check"
            value={flag == null ? "—" : flag ? "At risk" : "OK"}
            note="Stock vs sales until next delivery"
          />
          <Stat label="On hand" value={fmtUnits(onHand)} note={coverText(days)} />
          <Stat label="On order" value={fmtUnits(onOrder)} note={delivery ? `Next delivery ${fmtDate(delivery)}` : undefined} />
          <Stat label="Expected, next 4 weeks" value={fmtUnits(expected28)} note="units" />
          <Stat label="Order today" value={fmtUnits(order)} note={order === 1 ? "unit" : "units"} />
        </div>

        <section className="panel span-12" aria-label="Daily sales and forecast">
          <h3 className="panel__title">Daily sales, last 90 days and next 28</h3>
          {view.points.length === 0 ? (
            <Empty />
          ) : (
            <SalesChart
              data={view.points}
              today={view.today}
              height={280}
              ariaLabel={`${id}: units sold per day over the last 3 months, with expected sales and likely range for the next 4 weeks.`}
            />
          )}
        </section>

        <section className="panel span-6" aria-label="How the order is worked out">
          <h3 className="panel__title">How today's order is worked out</h3>
          {busy == null || onHand == null ? (
            <p className="muted">No order suggestion for this item yet.</p>
          ) : (
            <>
              <div className="calc" role="group" aria-label="Order calculation">
                <div className="calc__term">
                  <span className="calc__num">{busy.toFixed(1)}</span>
                  <span className="calc__lbl">Busy {busyDays}-day sales</span>
                </div>
                <span className="calc__op" aria-label="minus">−</span>
                <div className="calc__term">
                  <span className="calc__num">{fmtUnits(onHand)}</span>
                  <span className="calc__lbl">On hand</span>
                </div>
                <span className="calc__op" aria-label="minus">−</span>
                <div className="calc__term">
                  <span className="calc__num">{fmtUnits(onOrder)}</span>
                  <span className="calc__lbl">On order</span>
                </div>
                <span className="calc__op" aria-label="equals">=</span>
                <div className="calc__term calc__term--result">
                  <span className="calc__num">{fmtUnits(order)}</span>
                  <span className="calc__lbl">Order</span>
                </div>
              </div>
              <p className="note">
                "Busy" is the high end of the likely range, added up over the {leadDays}-day delivery time plus the{" "}
                {reviewDays} days until the next order: {busy.toFixed(1)} units. Take away stock on hand and on order
                ({raw != null ? raw.toFixed(1) : "—"}), round up, and never order below zero.
              </p>
            </>
          )}
        </section>

        <section className="panel span-6" aria-label="Running out">
          <h3 className="panel__title">Chance of running out vs the simple stock check</h3>
          <HBars
            labelWidth="10rem"
            max={1}
            data={[
              {
                id: "model",
                label: "Prediction (next 7 days)",
                value: prob ?? 0,
                valueText: prob == null ? "not scored" : fmtPct(prob),
                color: prob == null ? "var(--track)" : `var(--risk-${bandOfProb(prob)})`,
              },
              {
                id: "rule",
                label: "Simple stock check",
                value: flag ? 1 : 0,
                valueText: flag == null ? "—" : flag ? "at risk" : "OK",
                color: "var(--c-actual)",
              },
            ]}
          />
          <p className="note">
            {prob == null
              ? "The stockout prediction has not scored this item yet; the simple check compares stock with expected sales until the next delivery."
              : prob >= 0.5
                ? "Likely to run out within a week unless an order goes in."
                : prob >= 0.25
                  ? "Could run out; worth a look before the order goes in."
                  : "Unlikely to run out in the next week."}{" "}
            The prediction learns from stock levels, recent sales and the forecast; the simple check only asks whether
            stock covers expected sales until the next delivery.
          </p>
        </section>

        <section className="panel span-6" aria-label="Weekly sales, last 8 weeks">
          <h3 className="panel__title">Weekly sales, last 8 weeks</h3>
          {trend.length === 0 ? (
            <p className="muted">No weekly sales recorded.</p>
          ) : (
            <HBars
              labelWidth="6rem"
              data={trend.map((u, i) => {
                const end = asOf ? addDays(asOf, -7 * (trend.length - 1 - i)) : null;
                return {
                  id: String(i),
                  label: end ? `to ${fmtDate(end).replace(/ \d{4}$/, "")}` : `week ${i + 1}`,
                  value: u,
                  valueText: fmtUnits(u),
                  color: "var(--c-actual)",
                };
              })}
            />
          )}
        </section>

        <section className="panel span-6" aria-label="Details">
          <h3 className="panel__title">Details</h3>
          <dl className="facts">
            <div>
              <dt>Category</dt>
              <dd>
                <button type="button" className="linkish" onClick={() => nav.open({ view: "cat", id: row?.catId ?? label.category.toUpperCase() })}>
                  {label.category}
                </button>
              </dd>
            </div>
            <div>
              <dt>Department</dt>
              <dd>
                {row?.deptId ? (
                  <button type="button" className="linkish" onClick={() => nav.open({ view: "dept", id: row.deptId })}>
                    {label.sub}
                  </button>
                ) : (
                  label.dept || "—"
                )}
              </dd>
            </div>
            <div>
              <dt>Sales pattern</dt>
              <dd>{segmentName(d.segment) ?? row?.segment ?? "Not grouped yet"}</dd>
            </div>
            <div>
              <dt>Days of cover</dt>
              <dd>{daysShort(days)}</dd>
            </div>
            <div>
              <dt>Expected next 7 days</dt>
              <dd>
                {fmtUnits(view.week.reduce((a, f) => a + f.q50, 0))} units
              </dd>
            </div>
            <div>
              <dt>Forecast run</dt>
              <dd>
                {fmtDate(d.run_date)}
                {d.model_version ? `, model ${d.model_version}` : ""}
              </dd>
            </div>
          </dl>
        </section>
      </div>
    );
  }

  return (
    <Modal title={title} subtitle={sub} onClose={nav.close}>
      {body}
    </Modal>
  );
}
