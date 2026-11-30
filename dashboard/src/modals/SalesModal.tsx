import { useMemo } from "react";
import { byCategory, salesSummary, storeSeries, weeklySeries } from "../analytics";
import { HBars } from "../charts/Bars";
import { catColor } from "../charts/colors";
import { SalesChart, toSalesPoint } from "../charts/SalesChart";
import { WeeklyChart } from "../charts/WeeklyChart";
import { Modal } from "../components/Modal";
import { Delta, Empty, Stat } from "../components/ui";
import { useDashboard } from "../data";
import { fmtCompact, fmtDate, fmtUnits } from "../format";
import { useModalNav } from "../modalNav";
import { categoryName } from "../plain";

/** Store sales: daily history + forecast band, weekly view of the selected categories, split by category. */
export function SalesModal() {
  const { overview, rows, allRows, cat, store, asOf, runDate } = useDashboard();
  const nav = useModalNav();
  const { series, today } = useMemo(() => storeSeries(overview.data), [overview.data]);
  const points = useMemo(() => series.map(toSalesPoint), [series]);
  const sum = useMemo(() => salesSummary(rows), [rows]);
  const weeks = useMemo(() => weeklySeries(rows, asOf, runDate), [rows, asOf, runDate]);
  const cats = useMemo(() => byCategory(allRows), [allRows]);
  const fc = series.filter((p) => p.q50 != null);
  const peak = fc.reduce<{ date: string; v: number } | null>((m, p) => (p.q50! > (m?.v ?? -1) ? { date: p.date, v: p.q50! } : m), null);

  const scope = cat ? categoryName(cat) : "Whole store";
  return (
    <Modal title="Sales: last 90 days and next 4 weeks" subtitle={`Store ${store} · ${scope}`} onClose={nav.close}>
      <div className="mgrid">
        <div className="stats stats--4 span-12">
          <Stat
            label="Expected, next 4 weeks"
            value={`${fmtCompact(sum.next28)} units`}
            note={<Delta value={sum.change} suffix="vs last 4 weeks" />}
          />
          <Stat label="Sold, last 4 weeks" value={`${fmtCompact(sum.last28)} units`} />
          <Stat label="Expected per day" value={sum.next28 == null ? "—" : fmtUnits(sum.next28 / 28)} note="average, next 4 weeks" />
          <Stat label="Busiest expected day" value={peak ? fmtUnits(peak.v) : "—"} note={peak ? `${fmtDate(peak.date)}, whole store` : undefined} />
        </div>

        <section className="panel span-12">
          <h3 className="panel__title">Whole store, units per day</h3>
          {points.length === 0 ? (
            <Empty />
          ) : (
            <SalesChart
              data={points}
              today={today}
              height={320}
              ariaLabel="Store units sold per day over the last 3 months, with expected sales and likely range for the next 4 weeks."
            />
          )}
          <p className="note">
            The shaded band is the likely range: in testing, real sales fell inside it on about 8 days in 10. The daily
            series is for the whole store; category views below use weekly totals.
          </p>
        </section>

        <section className="panel span-7">
          <h3 className="panel__title">{scope}, units per week</h3>
          <WeeklyChart data={weeks} ariaLabel={`${scope}: units sold per week for 8 weeks, then expected units per week for 4 weeks.`} />
        </section>

        <section className="panel span-5">
          <h3 className="panel__title">Next 4 weeks by category</h3>
          <HBars
            data={cats.map((c) => ({
              id: c.id,
              label: c.label,
              value: c.expected28,
              valueText: fmtCompact(c.expected28),
              note: c.change != null ? `${c.change >= 0 ? "+" : "−"}${Math.abs(Math.round(c.change * 100))}% vs last 4 weeks` : undefined,
              color: catColor(c.id),
            }))}
            onOpen={(d) => nav.open({ view: "cat", id: d.id })}
          />
          <table className="table table--compact">
            <caption className="sr-only">Units by category, last 4 weeks and next 4 weeks</caption>
            <thead>
              <tr>
                <th scope="col">Category</th>
                <th scope="col" className="num">
                  Sold, last 4 wks
                </th>
                <th scope="col" className="num">
                  Expected, next 4 wks
                </th>
                <th scope="col" className="num">
                  Change
                </th>
              </tr>
            </thead>
            <tbody>
              {cats.map((c) => (
                <tr key={c.id}>
                  <th scope="row">{c.label}</th>
                  <td className="num">{fmtUnits(c.last28)}</td>
                  <td className="num">{fmtUnits(c.expected28)}</td>
                  <td className="num">
                    <Delta value={c.change} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>
    </Modal>
  );
}
