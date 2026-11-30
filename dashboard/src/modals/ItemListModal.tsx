import { useMemo } from "react";
import {
  bandOf,
  BANDS,
  byRisk,
  COVER_BUCKETS,
  coverBucketOf,
  coverBuckets,
  coverLabel,
  NO_SALES_BUCKET,
  riskMix,
  type Band,
} from "../analytics";
import { Columns } from "../charts/Bars";
import { DataTable } from "../components/DataTable";
import { Modal } from "../components/Modal";
import { Empty } from "../components/ui";
import { useDashboard } from "../data";
import { fmtUnits } from "../format";
import { useModalNav } from "../modalNav";
import { categoryName, NO_SALES_DAYS, plural, segmentName, type ProductRow } from "../plain";
import { itemColumns, skuSearch } from "./itemColumns";

type Kind = "risk" | "cover" | "segment";

/**
 * A filtered SKU list: a stockout-risk band (view=risk&band=likely), a days-of-cover bucket
 * (view=cover&band=0-3) or a sales-pattern group (view=segment&id=fast_steady). Follows the page's
 * category chips. Sortable, searchable, CSV and print.
 */
export function ItemListModal({ kind, band, id }: { kind: Kind; band: string; id: string }) {
  const { rows: pageRows, cat, store, asOf, leadDays, reviewDays } = useDashboard();
  const nav = useModalNav();
  const openSku = (sku: string) => nav.open({ view: "sku", id: sku });

  const riskBand = (BANDS.some((b) => b.id === band) ? band : band === "all" ? "all" : "likely") as Band | "all";
  const coverBand = band && (band === NO_SALES_BUCKET || COVER_BUCKETS.some((b) => b.id === band)) ? band : "";

  const rows = useMemo(() => {
    let out: ProductRow[];
    if (kind === "risk") out = riskBand === "all" ? pageRows.slice() : pageRows.filter((r) => bandOf(r) === riskBand);
    else if (kind === "cover") out = coverBand ? pageRows.filter((r) => coverBucketOf(r.daysLeft) === coverBand) : pageRows.slice();
    else out = pageRows.filter((r) => r.segmentId === id);
    return kind === "cover"
      ? out.sort((a, b) => (a.daysLeft ?? NO_SALES_DAYS + 1) - (b.daysLeft ?? NO_SALES_DAYS + 1))
      : out.sort(byRisk);
  }, [pageRows, kind, riskBand, coverBand, id]);

  const mix = useMemo(() => riskMix(pageRows), [pageRows]);
  const cover = useMemo(() => (kind === "cover" ? coverBuckets(pageRows) : null), [kind, pageRows]);
  const columns = useMemo(
    () =>
      itemColumns(
        kind === "cover"
          ? ["sku", "cover", "onHand", "onOrder", "expected", "risk", "order"]
          : ["sku", "trend", "risk", "onHand", "cover", "expected", "order", "segment"],
        openSku,
        { busyDays: leadDays + reviewDays, totals: true },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [kind, leadDays, reviewDays, nav.open],
  );

  const scope = cat ? `${categoryName(cat)} only` : "All categories";
  let title: string;
  let lead: string;
  if (kind === "risk") {
    const b = BANDS.find((x) => x.id === riskBand);
    title = b ? b.long : "All items by chance of running out";
    lead = "Chance of selling out within 7 days. Likely: 50% or more. Watch: 25–50%. OK: under 25%.";
  } else if (kind === "cover") {
    title = coverBand ? `Items with ${coverLabel(coverBand).toLowerCase()} of stock` : "Days of stock cover, all items";
    if (coverBand === NO_SALES_BUCKET) title = "Items with no sales expected";
    lead = "Cover is stock on hand divided by expected daily sales over the next 4 weeks.";
  } else {
    title = segmentName(id) ?? "Sales pattern group";
    lead = "Items grouped by how they sell: speed (fast, medium, slow) and how regular the sales are.";
  }

  const tabs =
    kind === "risk" ? (
      <div className="seg" role="group" aria-label="Risk band">
        {[...BANDS.map((b) => ({ id: b.id as string, label: b.label, n: mix[b.id] })), { id: "all", label: "All", n: mix.total }].map((t) => (
          <button
            key={t.id}
            type="button"
            className="seg__btn"
            aria-pressed={riskBand === t.id}
            onClick={() => nav.replace({ view: "risk", band: t.id })}
          >
            {t.label} <span className="seg__n">{fmtUnits(t.n)}</span>
          </button>
        ))}
      </div>
    ) : null;

  return (
    <Modal title={title} subtitle={`Store ${store} · ${scope} · ${fmtUnits(rows.length)} ${plural(rows.length, "item")}`} onClose={nav.close}>
      <div className="mgrid">
        <p className="lead span-12">{lead}</p>
        {tabs && <div className="span-12">{tabs}</div>}
        {cover && (
          <section className="panel span-12">
            <h3 className="panel__title">Pick a range</h3>
            <Columns
              height={140}
              data={[
                ...cover.buckets.map((b) => ({
                  id: b.id,
                  label: b.label,
                  value: b.count,
                  valueText: fmtUnits(b.count),
                  color: coverBand === b.id ? "var(--accent-strong)" : "var(--accent)",
                })),
                {
                  id: NO_SALES_BUCKET,
                  label: "No sales",
                  value: cover.noSales,
                  valueText: fmtUnits(cover.noSales),
                  color: coverBand === NO_SALES_BUCKET ? "var(--accent-strong)" : "var(--risk-ok)",
                },
              ]}
              onOpen={(d) => nav.replace({ view: "cover", band: d.id === coverBand ? "" : d.id })}
            />
          </section>
        )}
        <section className="panel span-12">
          {rows.length === 0 ? (
            <Empty title="No items in this group." />
          ) : (
            <DataTable
              rows={rows}
              columns={columns}
              rowKey={(r) => r.id}
              caption={title}
              searchText={skuSearch}
              csvName={`${kind}_${band || id || "all"}_${store}${cat ? `_${cat}` : ""}_${asOf ?? "latest"}.csv`}
              onRowOpen={(r) => openSku(r.id)}
              totalsLabel={(rs) => `Total, ${fmtUnits(rs.length)} ${plural(rs.length, "item")}`}
              rowClass={(r) => (r.riskLevel >= 3 ? "row--likely" : r.riskLevel === 2 ? "row--watch" : undefined)}
            />
          )}
        </section>
      </div>
    </Modal>
  );
}
