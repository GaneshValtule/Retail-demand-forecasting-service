import { useMemo } from "react";
import { Link } from "react-router-dom";
import { useStoreData } from "../components/Layout";
import { SalesChart, toSalesPoint } from "../components/SalesChart";
import { Big, Empty, ErrorBox, ItemCell, Lead, Loading, Note, PageHead, Section, StatusWord } from "../components/ui";
import { addDays, fmtChange, fmtDay, fmtUnits, fmtWeekday } from "../format";
import { useDocumentTitle } from "../hooks";
import { plural, type Tone } from "../plain";
import { assessReliability } from "../reliability";

const TOP_N = 5;

export default function Today() {
  useDocumentTitle("Today");
  const { overview, recs, metrics, rows, search } = useStoreData();

  const sales = useMemo(() => {
    const series = overview.data?.series ?? [];
    const hist = series.filter((p) => p.actual != null);
    const fut = series.filter((p) => p.actual == null && p.q50 != null);
    const next28 = fut.reduce((a, p) => a + (p.q50 ?? 0), 0);
    const last28 = hist.slice(-28).reduce((a, p) => a + (p.actual ?? 0), 0);
    return {
      points: series.map(toSalesPoint),
      today: hist.length ? hist[hist.length - 1].date : null,
      next28: fut.length ? next28 : null,
      change: fut.length && hist.length >= 28 && last28 > 0 ? next28 / last28 - 1 : null,
    };
  }, [overview.data]);

  const toOrder = useMemo(
    () =>
      rows
        .filter((r) => (r.order ?? 0) > 0)
        .sort((a, b) => b.riskLevel - a.riskLevel || (b.order ?? 0) - (a.order ?? 0)),
    [rows],
  );
  const short = rows.filter((r) => r.riskLevel >= 3);
  const rel = assessReliability(metrics.data);

  if ((overview.loading && !overview.data) || (recs.loading && !recs.data)) return <Loading />;
  if (overview.error) return <ErrorBox error={overview.error} onRetry={overview.reload} />;
  const asOf = overview.data?.run_date ?? null;
  if (!overview.data || (rows.length === 0 && sales.points.length === 0)) {
    return (
      <div className="page">
        <PageHead title="Today" />
        <Empty />
      </div>
    );
  }

  const units = toOrder.reduce((a, r) => a + (r.order ?? 0), 0);
  const delivery = asOf ? addDays(asOf, recs.data?.lead_time_days ?? 3) : null;
  const deliveryWord = delivery ? `${fmtWeekday(delivery)}'s delivery` : "the next delivery";

  const lines: { text: string; tone?: Tone }[] = [
    {
      text:
        toOrder.length > 0
          ? `Order today: ${fmtUnits(toOrder.length)} ${plural(toOrder.length, "line")}, ${fmtUnits(units)} units.`
          : "Nothing to order today.",
    },
    short.length > 0
      ? {
          text: `${fmtUnits(short.length)} ${plural(short.length, "item")} likely to run short before ${deliveryWord}.`,
          tone: "red",
        }
      : { text: `No items look likely to run short before ${deliveryWord}.` },
  ];
  if (sales.next28 != null) {
    lines.push({
      text: `Next 4 weeks: ~${fmtUnits(sales.next28)} units${sales.change != null ? ` (${fmtChange(sales.change)} vs last 4)` : ""}.`,
    });
  }
  if (rel.verdict !== "Not yet rated") {
    lines.push({ text: `Forecast check: ${rel.verdict.toLowerCase()}. ${rel.line}`, tone: rel.tone === "green" ? undefined : rel.tone });
  }

  return (
    <div className="page">
      <PageHead title="Today" dateline={asOf ? fmtDay(asOf) : undefined} />
      <Lead lines={lines} />

      <div className="split">
      <Section label="Store sales">
        {sales.next28 != null && (
          <Big
            value={`~${fmtUnits(sales.next28)}`}
            unit={`units next 4 weeks${sales.change != null ? `, ${fmtChange(sales.change)} vs last 4` : ""}`}
          />
        )}
        {sales.points.length === 0 ? (
          <Empty />
        ) : (
          <SalesChart
            data={sales.points}
            today={sales.today}
            ariaLabel="Store units sold per day over the last 3 months, with expected sales and range for the next 4 weeks."
          />
        )}
        <Note>Units per day, whole store. The shaded range shows where 8 in 10 days fell in testing.</Note>
      </Section>

      <Section
        label="Order"
        aside={
          toOrder.length > 0 ? (
            <Link to={`/order${search}`} className="go">
              Open order sheet
            </Link>
          ) : undefined
        }
      >
        {toOrder.length === 0 ? (
          <p>Nothing to order today.</p>
        ) : (
          <>
            <Big value={fmtUnits(units)} unit={`units across ${fmtUnits(toOrder.length)} ${plural(toOrder.length, "line")}`} />
            <table className="sheet sheet--compact">
              <caption className="sr-only">First {TOP_N} lines to order</caption>
              <thead>
                <tr>
                  <th scope="col">Item</th>
                  <th scope="col" className="num">
                    On hand
                  </th>
                  <th scope="col" className="num">
                    Order
                  </th>
                </tr>
              </thead>
              <tbody>
                {toOrder.slice(0, TOP_N).map((r) => (
                  <tr key={r.id} className={r.riskLevel >= 3 ? "row--short" : undefined}>
                    <td>
                      <Link className="plain" to={`/products/${encodeURIComponent(r.id)}${search}`}>
                        <ItemCell sku={r.id} sub={r.sub} risk={r.risk} />
                      </Link>
                    </td>
                    <td className="num">{fmtUnits(r.onHand)}</td>
                    <td className="num strong">{fmtUnits(r.order)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {toOrder.length > TOP_N && (
              <p className="more-link">
                <Link to={`/order${search}`}>
                  {fmtUnits(toOrder.length - TOP_N)} more {plural(toOrder.length - TOP_N, "line")} on the order sheet
                </Link>
              </p>
            )}
          </>
        )}
      </Section>

      </div>

      <Section
        label="Forecast check"
        aside={
          <Link to={`/reliability${search}`} className="go">
            Details
          </Link>
        }
      >
        <Big value={<StatusWord tone={rel.tone}>{rel.verdict}</StatusWord>} />
        <p>{rel.line}</p>
      </Section>
    </div>
  );
}
