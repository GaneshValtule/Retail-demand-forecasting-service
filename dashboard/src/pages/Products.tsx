import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useStoreData } from "../components/Layout";
import { Sparkline } from "../components/Sparkline";
import { SortTh } from "../components/table";
import { Empty, ErrorBox, ItemCell, Lead, Loading, Note, PageHead, RISK_FOOTNOTE, RiskPct } from "../components/ui";
import { fmtUnits } from "../format";
import { useDocumentTitle, useQueryParam, useSort } from "../hooks";
import { daysShort, NO_SALES_DAYS, plural, type ProductRow, type Tone } from "../plain";

const PAGE = 100;

// Ties: least cover first.
const byCoverAsc = (a: ProductRow, b: ProductRow) => (a.daysLeft ?? NO_SALES_DAYS) - (b.daysLeft ?? NO_SALES_DAYS);

export default function Products() {
  useDocumentTitle("Products");
  const { items, rows, search } = useStoreData();
  const [q, setQ] = useQueryParam("q");
  const [cat, setCat] = useQueryParam("cat");
  const [risk, setRisk] = useQueryParam("risk");
  const [seg, setSeg] = useQueryParam("seg");
  const [limit, setLimit] = useState(PAGE);

  const categories = useMemo(() => Array.from(new Set(rows.map((r) => r.category))).sort(), [rows]);
  const segments = useMemo(
    () => Array.from(new Set(rows.map((r) => r.segment).filter((s): s is string => !!s))).sort(),
    [rows],
  );
  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return rows.filter(
      (r) =>
        (!needle || r.id.toLowerCase().includes(needle) || r.sub.toLowerCase().includes(needle)) &&
        (!cat || r.category === cat) &&
        (!seg || r.segment === seg) &&
        (risk !== "1" || r.riskLevel >= 3),
    );
  }, [rows, q, cat, seg, risk]);
  const { sorted, key, dir, toggle } = useSort<ProductRow, keyof ProductRow>(filtered, "riskScore", "desc", byCoverAsc);

  if (items.loading && !items.data) return <Loading />;
  if (items.error) return <ErrorBox error={items.error} onRetry={items.reload} />;
  if (rows.length === 0) {
    return (
      <div className="page">
        <PageHead title="Products" />
        <Empty />
      </div>
    );
  }

  const short = rows.filter((r) => r.riskLevel >= 3).length;
  const lowCover = rows.filter((r) => r.daysLeft != null && r.daysLeft < 7).length;
  const lines: { text: string; tone?: Tone }[] = [
    {
      text:
        `${fmtUnits(rows.length)} ${plural(rows.length, "item")} in range. ` +
        (lowCover > 0 ? `${fmtUnits(lowCover)} under a week of cover.` : "All have at least a week of cover."),
    },
  ];
  const scoredN = rows.filter((r) => r.riskProb != null).length;
  if (scoredN > 0) {
    const likely = rows.filter((r) => (r.riskProb ?? 0) >= 0.5).length;
    if (likely > 0) lines.push({ text: `${fmtUnits(likely)} likely to run out within 7 days.`, tone: "red" });
  } else if (short > 0) {
    lines.push({ text: `${fmtUnits(short)} likely to run short before the next delivery.`, tone: "red" });
  }

  const th = (label: string, k: keyof ProductRow, numeric = false) => (
    <SortTh label={label} sortKey={k} activeKey={key} dir={dir} onSort={toggle} numeric={numeric} />
  );

  return (
    <div className="page">
      <PageHead title="Products" />
      <Lead lines={lines} />

      <div className="toolbar">
        <input
          type="search"
          className="input"
          placeholder="Find a SKU"
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setLimit(PAGE);
          }}
          aria-label="Find a SKU"
        />
        <select className="input" value={cat} onChange={(e) => setCat(e.target.value)} aria-label="Category">
          <option value="">All categories</option>
          {categories.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <details className="more" open={risk === "1" || !!seg || undefined}>
          <summary>More filters</summary>
          <label className="toggle">
            <input type="checkbox" checked={risk === "1"} onChange={(e) => setRisk(e.target.checked ? "1" : "")} />
            Likely to run out only
          </label>
          {segments.length > 0 && (
            <label className="field">
              <span>Sales pattern</span>
              <select className="input" value={seg} onChange={(e) => setSeg(e.target.value)}>
                <option value="">All</option>
                {segments.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
          )}
        </details>
      </div>

      {sorted.length === 0 ? (
        <Empty title="No items match." />
      ) : (
        <div className="sheet-wrap">
          <table className="sheet sheet--stack">
            <caption className="sr-only">Products, {sorted.length} items</caption>
            <thead>
              <tr>
                {th("SKU", "id")}
                <th scope="col" className="col-trend">
                  Last 8 wks
                </th>
                {th("Stockout risk", "riskScore", true)}
                {th("Next 4 wks", "expected28", true)}
                {th("On hand", "onHand", true)}
                {th("Cover, days", "daysLeft", true)}
              </tr>
            </thead>
            <tbody>
              {sorted.slice(0, limit).map((r) => (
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
                  <td className="num" data-label="Next 4 wks">
                    {fmtUnits(r.expected28)}
                  </td>
                  <td className="num" data-label="On hand">
                    {fmtUnits(r.onHand)}
                  </td>
                  <td className="num" data-label="Cover, days">
                    {daysShort(r.daysLeft)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {sorted.length > limit && (
        <p className="more-link">
          Showing {fmtUnits(limit)} of {fmtUnits(sorted.length)}.{" "}
          <button type="button" className="linkbtn" onClick={() => setLimit((l) => l + PAGE)}>
            Show {fmtUnits(Math.min(PAGE, sorted.length - limit))} more
          </button>
        </p>
      )}
      <Note>
        Stockout risk is the chance of running out within 7 days; "likely" means 50% or more. Last 8 wks is weekly
        units sold, highlighted when the last 4 weeks moved 25% or more against the 4 before. Next 4 wks is expected
        units over 28 days. Cover is on hand divided by expected daily sales.
        {rows.some((r) => r.riskProb != null) && ` ${RISK_FOOTNOTE}`}
      </Note>
    </div>
  );
}
