import { useMemo, useState } from "react";
import { byDept, byRisk, orderSummary, riskMix } from "../analytics";
import { HBars } from "../charts/Bars";
import { catColor } from "../charts/colors";
import { DataTable } from "../components/DataTable";
import { Modal } from "../components/Modal";
import { Empty, Stat } from "../components/ui";
import { useDashboard } from "../data";
import { addDays, fmtCompact, fmtDay, fmtUnits } from "../format";
import { useModalNav } from "../modalNav";
import { categoryName, plural } from "../plain";
import { itemColumns, skuSearch } from "./itemColumns";

/** The full order sheet: every line to order, most likely to run short first, with totals, CSV and print. */
export function OrderModal() {
  const { rows: pageRows, cat, store, runDate, asOf, leadDays, reviewDays } = useDashboard();
  const nav = useModalNav();
  const [onlyToOrder, setOnlyToOrder] = useState(true);
  const busyDays = leadDays + reviewDays;

  const recRows = useMemo(() => pageRows.filter((r) => r.order != null), [pageRows]);
  const rows = useMemo(
    () => recRows.filter((r) => !onlyToOrder || (r.order ?? 0) > 0).sort(byRisk),
    [recRows, onlyToOrder],
  );
  const sum = useMemo(() => orderSummary(recRows), [recRows]);
  const toOrder = useMemo(() => recRows.filter((r) => (r.order ?? 0) > 0), [recRows]);
  const short = useMemo(() => riskMix(toOrder).likely, [toOrder]);
  const depts = useMemo(() => byDept(toOrder).sort((a, b) => b.orderUnits - a.orderUnits), [toOrder]);
  const columns = useMemo(
    () =>
      itemColumns(["sku", "trend", "risk", "onHand", "onOrder", "busy", "cover", "order"], (id) => nav.open({ view: "sku", id }), {
        busyDays,
        totals: true,
      }),
    [busyDays, nav],
  );

  const orderDate = runDate ?? asOf;
  const delivery = asOf ? addDays(asOf, leadDays) : null;

  return (
    <Modal
      title="Order sheet"
      subtitle={`Store ${store} · ${cat ? `${categoryName(cat)} only` : "All categories"} · order date ${fmtDay(orderDate)}`}
      onClose={nav.close}
    >
      {recRows.length === 0 ? (
        <Empty />
      ) : (
        <div className="mgrid">
          <div className="stats stats--4 span-12">
            <Stat label="Lines to order" value={fmtUnits(sum.lines)} note={`of ${fmtUnits(sum.scored)} items`} />
            <Stat label="Units to order" value={fmtUnits(sum.units)} />
            <Stat label="Likely to run short" value={fmtUnits(short)} note="listed first" />
            <Stat label="Expected delivery" value={fmtDay(delivery)} note={`covers ${busyDays} days (${leadDays} delivery + ${reviewDays} to next order)`} />
          </div>

          <section className="panel span-12 no-print">
            <h3 className="panel__title">Units to order by department</h3>
            <HBars
              data={depts.map((d) => ({
                id: d.id,
                label: d.label,
                value: d.orderUnits,
                valueText: `${fmtCompact(d.orderUnits)} units`,
                note: `${fmtUnits(d.orderLines)} ${plural(d.orderLines, "line")}`,
                color: catColor(d.catId),
              }))}
              onOpen={(d) => nav.open({ view: "dept", id: d.id })}
            />
          </section>

          <section className="panel span-12">
            <DataTable
              rows={rows}
              columns={columns}
              rowKey={(r) => r.id}
              caption="Order sheet"
              searchText={skuSearch}
              csvName={`order-sheet_${store}${cat ? `_${cat}` : ""}_${orderDate ?? "latest"}.csv`}
              onRowOpen={(r) => nav.open({ view: "sku", id: r.id })}
              totalsLabel={(rs) => `Total, ${fmtUnits(rs.length)} ${plural(rs.length, "line")}`}
              rowClass={(r) => (r.riskLevel >= 3 ? "row--likely" : r.riskLevel === 2 ? "row--watch" : undefined)}
              empty="Nothing to order today."
              toolbar={
                <label className="toggle">
                  <input type="checkbox" checked={onlyToOrder} onChange={(e) => setOnlyToOrder(e.target.checked)} />
                  Lines to order only
                </label>
              }
            />
            <p className="note">
              Order qty covers a busy {busyDays} days ({leadDays}-day delivery plus {reviewDays} days to the next order),
              less stock on hand and on order, rounded up. "Busy" is the high end of the likely range. Chance of running
              out comes from a model trained on simulated stock levels.
            </p>
            <p className="signoff print-only">Checked by ____________________ Date ____________</p>
          </section>
        </div>
      )}
    </Modal>
  );
}
