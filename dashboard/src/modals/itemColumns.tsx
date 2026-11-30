import type { Column } from "../components/DataTable";
import { ItemCell, RiskBar } from "../components/ui";
import { MiniTrend } from "../charts/Sparkline";
import { fmtUnits } from "../format";
import { daysShort, NO_SALES_DAYS, type ProductRow } from "../plain";

type Key = "sku" | "trend" | "risk" | "onHand" | "onOrder" | "busy" | "cover" | "expected" | "order" | "segment";

const round = (v: number | null) => (v == null ? "" : Math.round(v));

/** Shared SKU table columns; pick the ones a modal needs, in order. */
export function itemColumns(
  keys: Key[],
  openSku: (id: string) => void,
  opts: { busyDays?: number; totals?: boolean } = {},
): Column<ProductRow>[] {
  const busyDays = opts.busyDays ?? 10;
  const all: Record<Key, Column<ProductRow>> = {
    sku: {
      key: "sku",
      header: "SKU",
      sort: (r) => r.id,
      render: (r) => <ItemCell sku={r.id} sub={r.sub} onOpen={() => openSku(r.id)} />,
      csv: (r) => r.id,
    },
    trend: {
      key: "trend",
      header: "Last 8 weeks",
      className: "col-trend",
      render: (r) => <MiniTrend values={r.trend} />,
      csv: (r) => r.trend.join(" "),
    },
    risk: {
      key: "risk",
      header: "Chance of running out (7 days)",
      numeric: true,
      sort: (r) => r.riskScore,
      render: (r) => <RiskBar prob={r.riskProb} flag={r.ruleFlag} />,
      csv: (r) => (r.riskProb == null ? "" : Math.round(r.riskProb * 100)),
    },
    onHand: {
      key: "onHand",
      header: "On hand",
      numeric: true,
      sort: (r) => r.onHand,
      render: (r) => fmtUnits(r.onHand),
      csv: (r) => round(r.onHand),
      total: opts.totals ? (rs) => fmtUnits(rs.reduce((a, r) => a + (r.onHand ?? 0), 0)) : undefined,
    },
    onOrder: {
      key: "onOrder",
      header: "On order",
      numeric: true,
      sort: (r) => r.onOrder,
      render: (r) => fmtUnits(r.onOrder),
      csv: (r) => round(r.onOrder),
      total: opts.totals ? (rs) => fmtUnits(rs.reduce((a, r) => a + (r.onOrder ?? 0), 0)) : undefined,
    },
    busy: {
      key: "busy",
      header: `Busy ${busyDays}-day sales`,
      numeric: true,
      sort: (r) => r.busyDemand,
      render: (r) => fmtUnits(r.busyDemand),
      csv: (r) => round(r.busyDemand),
    },
    cover: {
      key: "cover",
      header: "Cover, days",
      numeric: true,
      sort: (r) => r.daysLeft,
      render: (r) => daysShort(r.daysLeft),
      csv: (r) => (r.daysLeft == null || r.daysLeft >= NO_SALES_DAYS ? "" : Math.round(r.daysLeft)),
    },
    expected: {
      key: "expected",
      header: "Expected, 4 weeks",
      numeric: true,
      sort: (r) => r.expected28,
      render: (r) => fmtUnits(r.expected28),
      csv: (r) => round(r.expected28),
      total: opts.totals ? (rs) => fmtUnits(rs.reduce((a, r) => a + (r.expected28 ?? 0), 0)) : undefined,
    },
    order: {
      key: "order",
      header: "Order qty",
      numeric: true,
      className: "qty",
      sort: (r) => r.order,
      render: (r) => fmtUnits(r.order),
      csv: (r) => round(r.order),
      total: opts.totals ? (rs) => fmtUnits(rs.reduce((a, r) => a + (r.order ?? 0), 0)) : undefined,
    },
    segment: {
      key: "segment",
      header: "Sales pattern",
      sort: (r) => r.segment,
      render: (r) => r.segment ?? "—",
      csv: (r) => r.segment ?? "",
    },
  };
  const cols = keys.map((k) => all[k]);
  // The CSV also carries category and dept, right after the SKU.
  const extra: Column<ProductRow>[] = [
    { key: "cat", header: "Category", csvOnly: true, render: () => null, csv: (r) => r.category },
    { key: "dept", header: "Dept", csvOnly: true, render: () => null, csv: (r) => r.dept },
  ];
  return keys[0] === "sku" ? [cols[0], ...extra, ...cols.slice(1)] : cols;
}

export const skuSearch = (r: ProductRow) => `${r.id} ${r.sub} ${r.segment ?? ""}`;
