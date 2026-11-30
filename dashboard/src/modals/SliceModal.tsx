import { useMemo } from "react";
import { byDept, deptLabel, medianCover, riskMix, sliceStats, weeklySeries } from "../analytics";
import { HBars } from "../charts/Bars";
import { catColor } from "../charts/colors";
import { WeeklyChart } from "../charts/WeeklyChart";
import { DataTable } from "../components/DataTable";
import { Modal } from "../components/Modal";
import { Delta, Empty, Stat } from "../components/ui";
import { useDashboard } from "../data";
import { fmtCompact, fmtUnits } from "../format";
import { useModalNav } from "../modalNav";
import { byRisk } from "../analytics";
import { categoryName, daysShort, plural } from "../plain";
import { itemColumns, skuSearch } from "./itemColumns";

/** Analysis of one department (view=dept&id=FOODS_3) or category (view=cat&id=FOODS). */
export function SliceModal({ kind, id }: { kind: "dept" | "cat"; id: string }) {
  const { allRows, asOf, runDate, store, leadDays, reviewDays } = useDashboard();
  const nav = useModalNav();
  const openSku = (sku: string) => nav.open({ view: "sku", id: sku });

  const rows = useMemo(
    () => allRows.filter((r) => (kind === "dept" ? r.deptId === id : r.catId === id.toUpperCase())).sort(byRisk),
    [allRows, kind, id],
  );
  const label = kind === "dept" ? deptLabel(id) : categoryName(id);
  const stats = useMemo(() => sliceStats(id, label, rows[0]?.catId ?? "", rows), [id, label, rows]);
  const mix = useMemo(() => riskMix(rows), [rows]);
  const weeks = useMemo(() => weeklySeries(rows, asOf, runDate), [rows, asOf, runDate]);
  const depts = useMemo(() => (kind === "cat" ? byDept(rows) : []), [kind, rows]);
  const columns = useMemo(
    () => itemColumns(["sku", "trend", "risk", "onHand", "cover", "expected", "order", "segment"], openSku, { busyDays: leadDays + reviewDays }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [leadDays, reviewDays, nav.open],
  );

  const title = kind === "dept" ? label : `${label}, all departments`;
  return (
    <Modal title={title} subtitle={`Store ${store} · ${fmtUnits(rows.length)} ${plural(rows.length, "item")}`} onClose={nav.close}>
      {rows.length === 0 ? (
        <Empty title={`No items found for ${label}.`} />
      ) : (
        <div className="mgrid">
          <div className="stats stats--5 span-12">
            <Stat
              label="Expected sales, next 4 weeks"
              value={`${fmtCompact(stats.expected28)} units`}
              note={<Delta value={stats.change} suffix="vs last 4 weeks" />}
            />
            <Stat label="Items to order today" value={fmtUnits(stats.orderLines)} note={`${fmtUnits(stats.orderUnits)} units`} />
            <Stat label="Likely to run out in 7 days" value={fmtUnits(mix.likely)} note={`${fmtUnits(mix.watch)} more to watch`} />
            <Stat label="Median days of cover" value={daysShort(medianCover(rows))} note="stock ÷ expected daily sales" />
            <Stat label="Sold, last 4 weeks" value={`${fmtCompact(stats.last28)} units`} />
          </div>

          <section className={`panel ${kind === "cat" ? "span-7" : "span-12"}`}>
            <h3 className="panel__title">Weekly sales, last 8 weeks and next 4</h3>
            <WeeklyChart data={weeks} ariaLabel={`${label}: units sold per week for 8 weeks, then expected units per week for 4 weeks.`} />
          </section>

          {kind === "cat" && (
            <section className="panel span-5">
              <h3 className="panel__title">Expected sales by department, next 4 weeks</h3>
              <HBars
                data={depts.map((d) => ({
                  id: d.id,
                  label: d.label,
                  value: d.expected28,
                  valueText: fmtCompact(d.expected28),
                  note: `${fmtUnits(d.likely)} likely to run out`,
                  color: catColor(d.catId),
                }))}
                onOpen={(d) => nav.open({ view: "dept", id: d.id })}
              />
            </section>
          )}

          <section className="panel span-12">
            <h3 className="panel__title">Items, most likely to run out first</h3>
            <DataTable
              rows={rows}
              columns={columns}
              rowKey={(r) => r.id}
              caption={`${label} items`}
              initialSort={{ key: "risk", dir: "desc" }}
              searchText={skuSearch}
              csvName={`${kind}_${id}_${store}_${asOf ?? "latest"}.csv`}
              onRowOpen={(r) => openSku(r.id)}
              rowClass={(r) => (r.riskLevel >= 3 ? "row--likely" : r.riskLevel === 2 ? "row--watch" : undefined)}
            />
          </section>
        </div>
      )}
    </Modal>
  );
}
