import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useStoreData } from "../components/Layout";
import { Sparkline } from "../components/Sparkline";
import { SortTh } from "../components/table";
import { Empty, ErrorBox, ItemCell, Lead, Loading, Note, PageHead, RISK_FOOTNOTE, RiskPct } from "../components/ui";
import { downloadCsv, toCsv, type CsvColumn } from "../csv";
import { addDays, fmtDay, fmtUnits } from "../format";
import { useDocumentTitle, useSort } from "../hooks";
import { daysShort, NO_SALES_DAYS, plural, type ProductRow, type Tone } from "../plain";

const csvColumns = (busyDays: number): CsvColumn<ProductRow>[] => [
  { header: "SKU", value: (r) => r.id },
  { header: "Category", value: (r) => r.category },
  { header: "Dept", value: (r) => r.dept },
  { header: "On hand", value: (r) => (r.onHand == null ? "" : Math.round(r.onHand)) },
  { header: "On order", value: (r) => (r.onOrder == null ? "" : Math.round(r.onOrder)) },
  { header: `Busy ${busyDays}-day sales`, value: (r) => (r.busyDemand == null ? "" : Math.round(r.busyDemand)) },
  { header: "Days of cover", value: (r) => (r.daysLeft == null || r.daysLeft >= NO_SALES_DAYS ? "" : Math.round(r.daysLeft)) },
  { header: "Stockout risk %", value: (r) => (r.riskProb == null ? "" : Math.round(r.riskProb * 100)) },
  { header: "Simple stock check", value: (r) => (r.ruleFlag == null ? "" : r.ruleFlag ? "at risk" : "ok") },
  { header: "Order qty", value: (r) => (r.order == null ? "" : Math.round(r.order)) },
];

// Most likely to run short first, then the biggest order.
const byOrderDesc = (a: ProductRow, b: ProductRow) => (b.order ?? 0) - (a.order ?? 0);

export default function Order() {
  useDocumentTitle("Order sheet");
  const { recs, rows, search, store } = useStoreData();
  const [onlyToOrder, setOnlyToOrder] = useState(true);
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("");

  const lead = recs.data?.lead_time_days ?? 3;
  const review = recs.data?.review_days ?? 7;
  const busyDays = lead + review;

  const recRows = useMemo(() => rows.filter((r) => r.order != null), [rows]);
  const categories = useMemo(() => Array.from(new Set(recRows.map((r) => r.category))).sort(), [recRows]);
  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return recRows.filter(
      (r) =>
        (!onlyToOrder || (r.order ?? 0) > 0) &&
        (!cat || r.category === cat) &&
        (!needle || r.id.toLowerCase().includes(needle) || r.sub.toLowerCase().includes(needle)),
    );
  }, [recRows, onlyToOrder, cat, q]);
  const { sorted, key, dir, toggle } = useSort<ProductRow, keyof ProductRow>(filtered, "riskScore", "desc", byOrderDesc);

  if (recs.loading && !recs.data) return <Loading />;
  if (recs.error) return <ErrorBox error={recs.error} onRetry={recs.reload} />;
  const asOf = recs.data?.run_date ?? null;
  if (!recs.data || recRows.length === 0) {
    return (
      <div className="page">
        <PageHead title="Order sheet" />
        <Empty />
      </div>
    );
  }

  const toOrder = recRows.filter((r) => (r.order ?? 0) > 0);
  const units = toOrder.reduce((a, r) => a + (r.order ?? 0), 0);
  const short = toOrder.filter((r) => r.riskLevel >= 3).length;
  const shownUnits = sorted.reduce((a, r) => a + (r.order ?? 0), 0);
  const delivery = asOf ? addDays(asOf, lead) : null;

  const lines: { text: string; tone?: Tone }[] = [
    {
      text:
        toOrder.length > 0
          ? `${fmtUnits(toOrder.length)} ${plural(toOrder.length, "line")}, ${fmtUnits(units)} units.`
          : "Nothing to order today.",
    },
  ];
  if (short > 0) {
    lines.push({ text: `${fmtUnits(short)} likely to run short before delivery. Listed first.`, tone: "red" });
  }

  const th = (label: string, k: keyof ProductRow, numeric = false) => (
    <SortTh label={label} sortKey={k} activeKey={key} dir={dir} onSort={toggle} numeric={numeric} />
  );

  const exportCsv = () => downloadCsv(`order-sheet_${store}_${asOf ?? "latest"}.csv`, toCsv(sorted, csvColumns(busyDays)));

  return (
    <div className="page">
      <PageHead title="Order sheet">
        <dl className="po">
          <div>
            <dt>Store</dt>
            <dd>{store}</dd>
          </div>
          <div>
            <dt>Order date</dt>
            <dd>{fmtDay(asOf)}</dd>
          </div>
          <div>
            <dt>Expected delivery</dt>
            <dd>{fmtDay(delivery)}</dd>
          </div>
          <div>
            <dt>Covers</dt>
            <dd>
              {busyDays} days ({lead} delivery + {review} to next order)
            </dd>
          </div>
        </dl>
      </PageHead>
      <Lead lines={lines} />

      <div className="toolbar no-print">
        <input
          type="search"
          className="input"
          placeholder="Find a SKU"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          aria-label="Find a SKU"
        />
        <label className="toggle">
          <input type="checkbox" checked={onlyToOrder} onChange={(e) => setOnlyToOrder(e.target.checked)} />
          Lines to order only
        </label>
        <details className="more">
          <summary>More filters</summary>
          <label className="field">
            <span>Category</span>
            <select className="input" value={cat} onChange={(e) => setCat(e.target.value)}>
              <option value="">All</option>
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
        </details>
        <span className="toolbar__actions">
          <button type="button" className="btn" onClick={() => window.print()} disabled={sorted.length === 0}>
            Print
          </button>
          <button type="button" className="btn btn--accent" onClick={exportCsv} disabled={sorted.length === 0}>
            Download CSV
          </button>
        </span>
      </div>

      {sorted.length === 0 ? (
        <Empty title={q || cat ? "No lines match." : "Nothing to order today."} />
      ) : (
        <div className="sheet-wrap">
          <table className="sheet sheet--po sheet--stack">
            <caption className="sr-only">Order sheet, {sorted.length} lines</caption>
            <thead>
              <tr>
                {th("SKU", "id")}
                <th scope="col" className="col-trend">
                  Last 8 wks
                </th>
                {th("Stockout risk", "riskScore", true)}
                {th("On hand + order", "onHand", true)}
                {th("Cover, days", "daysLeft", true)}
                {th("Order qty", "order", true)}
              </tr>
            </thead>
            <tbody>
              {sorted.map((r) => (
                <tr key={r.id} className={r.riskLevel >= 3 ? "row--short" : r.riskLevel === 2 ? "row--watch" : undefined}>
                  <td>
                    <Link className="plain" to={`/products/${encodeURIComponent(r.id)}${search}`}>
                      <ItemCell sku={r.id} sub={r.sub} />
                    </Link>
                  </td>
                  <td className="col-trend" data-label="Last 8 wks">
                    <Sparkline values={r.trend} />
                  </td>
                  <td className="num" data-label="Stockout risk">
                    <RiskPct prob={r.riskProb} flag={r.ruleFlag} />
                  </td>
                  <td className="num" data-label="On hand + order">
                    {fmtUnits(r.onHand)}
                    <span className="plus"> + {fmtUnits(r.onOrder)}</span>
                  </td>
                  <td className="num" data-label="Cover, days">
                    {daysShort(r.daysLeft)}
                  </td>
                  <td className="num qty" data-label="Order qty">
                    {fmtUnits(r.order)}
                  </td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <th scope="row">
                  Total, {fmtUnits(sorted.length)} {plural(sorted.length, "line")}
                </th>
                <td className="col-trend" />
                <td className="num" />
                <td className="num" />
                <td className="num" />
                <td className="num qty" data-label="Total units">
                  {fmtUnits(shownUnits)}
                </td>
              </tr>
            </tfoot>
          </table>
        </div>
      )}

      <Note>
        Order qty covers a busy {busyDays} days ({lead}-day delivery plus {review} days to the next order), less stock on
        hand and on order. "Busy" is the high end of the forecast range. Cover is on hand divided by expected daily sales.
        {recRows.some((r) => r.riskProb != null)
          ? ` Stockout risk is the chance of running out within 7 days; "likely" means 50% or more. ${RISK_FOOTNOTE}`
          : " Stockout risk shows the simple stock check until the model has scored items."}
      </Note>
      <p className="signoff print-only">Checked by ____________________ Date ____________</p>
    </div>
  );
}
