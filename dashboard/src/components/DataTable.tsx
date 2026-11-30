import { useEffect, useMemo, useState, type ReactNode } from "react";
import { downloadCsv, toCsv } from "../csv";
import { fmtUnits } from "../format";
import type { SortDir } from "../hooks";

export interface Column<T> {
  key: string;
  header: string;
  numeric?: boolean;
  /** Value used for sorting; omit to make the column unsortable. */
  sort?: (r: T) => number | string | null | undefined;
  render: (r: T) => ReactNode;
  /** CSV cell; omit to leave the column out of the CSV. */
  csv?: (r: T) => string | number | boolean | null | undefined;
  /** Footer cell for the totals row. */
  total?: (rows: T[]) => ReactNode;
  className?: string;
  /** Only in the CSV, not shown in the table. */
  csvOnly?: boolean;
}

function cmp(a: unknown, b: unknown): number {
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b), undefined, { numeric: true });
}

/**
 * Sortable, searchable, paginated table with CSV export and print. Long lists render 100 rows a page;
 * printing renders every row of the current filter.
 */
export function DataTable<T>({
  rows,
  columns,
  rowKey,
  caption,
  initialSort,
  searchText,
  searchLabel = "Find a SKU",
  csvName,
  printable = true,
  pageSize = 100,
  onRowOpen,
  rowClass,
  totalsLabel,
  toolbar,
  empty = "No rows.",
}: {
  rows: T[];
  columns: Column<T>[];
  rowKey: (r: T) => string;
  caption: string;
  initialSort?: { key: string; dir: SortDir };
  searchText?: (r: T) => string;
  searchLabel?: string;
  csvName?: string;
  printable?: boolean;
  pageSize?: number;
  /** Mouse click anywhere on a row; keyboard users use the button in the first cell. */
  onRowOpen?: (r: T) => void;
  rowClass?: (r: T) => string | undefined;
  /** Label of the totals row; shown when any column has `total`. */
  totalsLabel?: (rows: T[]) => ReactNode;
  toolbar?: ReactNode;
  empty?: string;
}) {
  const [q, setQ] = useState("");
  const [sortKey, setSortKey] = useState(initialSort?.key ?? "");
  const [dir, setDir] = useState<SortDir>(initialSort?.dir ?? "desc");
  const [page, setPage] = useState(0);
  const [printAll, setPrintAll] = useState(false);

  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    if (!needle || !searchText) return rows;
    return rows.filter((r) => searchText(r).toLowerCase().includes(needle));
  }, [rows, q, searchText]);

  const sorted = useMemo(() => {
    const col = columns.find((c) => c.key === sortKey);
    if (!col?.sort) return filtered;
    const get = col.sort;
    const keyed = filtered.map((r, i) => ({ r, v: get(r), i }));
    keyed.sort((a, b) => {
      // Missing values always last, whatever the direction; ties keep the incoming order.
      if (a.v == null || b.v == null) return a.v == null && b.v == null ? a.i - b.i : a.v == null ? 1 : -1;
      const c = cmp(a.v, b.v);
      return c === 0 ? a.i - b.i : dir === "asc" ? c : -c;
    });
    return keyed.map((k) => k.r);
  }, [filtered, columns, sortKey, dir]);

  useEffect(() => setPage(0), [q, sortKey, dir, rows]);

  useEffect(() => {
    if (!printAll) return;
    const t = window.setTimeout(() => {
      window.print();
      setPrintAll(false);
    }, 50);
    return () => window.clearTimeout(t);
  }, [printAll]);

  const pages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const cur = Math.min(page, pages - 1);
  const shown = printAll ? sorted : sorted.slice(cur * pageSize, cur * pageSize + pageSize);
  const visible = columns.filter((c) => !c.csvOnly);
  const hasTotals = visible.some((c) => c.total !== undefined);

  const toggle = (c: Column<T>) => {
    if (!c.sort) return;
    if (c.key === sortKey) setDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(c.key);
      setDir(c.numeric ? "desc" : "asc");
    }
  };

  const exportCsv = () => {
    if (!csvName) return;
    const cols = columns.filter((c) => c.csv).map((c) => ({ header: c.header, value: c.csv! }));
    downloadCsv(csvName, toCsv(sorted, cols));
  };

  return (
    <div className="dt">
      <div className="dt__bar no-print">
        {searchText && (
          <input
            type="search"
            className="input"
            placeholder={searchLabel}
            aria-label={searchLabel}
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        )}
        {toolbar}
        <span className="dt__count" aria-live="polite">
          {fmtUnits(sorted.length)} {sorted.length === 1 ? "row" : "rows"}
        </span>
        <span className="dt__actions">
          {printable && (
            <button type="button" className="btn" onClick={() => setPrintAll(true)} disabled={sorted.length === 0}>
              Print
            </button>
          )}
          {csvName && (
            <button type="button" className="btn btn--primary" onClick={exportCsv} disabled={sorted.length === 0}>
              Download CSV
            </button>
          )}
        </span>
      </div>

      {sorted.length === 0 ? (
        <p className="state">{q ? "No rows match that search." : empty}</p>
      ) : (
        <div className="dt__scroll">
          <table className="table">
            <caption className="sr-only">
              {caption}, {sorted.length} rows
            </caption>
            <thead>
              <tr>
                {visible.map((c) => {
                  const active = c.key === sortKey;
                  return (
                    <th
                      key={c.key}
                      scope="col"
                      className={[c.numeric ? "num" : "", c.className ?? ""].join(" ").trim() || undefined}
                      aria-sort={c.sort ? (active ? (dir === "asc" ? "ascending" : "descending") : "none") : undefined}
                    >
                      {c.sort ? (
                        <button type="button" className={`sort${active ? " sort--active" : ""}`} onClick={() => toggle(c)}>
                          {c.header}
                          <span className="sort__arrow" aria-hidden="true">
                            {active ? (dir === "asc" ? "▲" : "▼") : ""}
                          </span>
                        </button>
                      ) : (
                        c.header
                      )}
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr
                  key={rowKey(r)}
                  className={[onRowOpen ? "row--open" : "", rowClass?.(r) ?? ""].join(" ").trim() || undefined}
                  onClick={
                    onRowOpen
                      ? (e) => {
                          if ((e.target as HTMLElement).closest("button, a, input")) return;
                          onRowOpen(r);
                        }
                      : undefined
                  }
                >
                  {visible.map((c) => (
                    <td
                      key={c.key}
                      data-label={c.header}
                      className={[c.numeric ? "num" : "", c.className ?? ""].join(" ").trim() || undefined}
                    >
                      {c.render(r)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
            {hasTotals && (
              <tfoot>
                <tr>
                  {visible.map((c, i) => (
                    <td key={c.key} className={[c.numeric ? "num" : "", c.className ?? ""].join(" ").trim() || undefined}>
                      {i === 0 ? totalsLabel?.(sorted) : c.total?.(sorted)}
                    </td>
                  ))}
                </tr>
              </tfoot>
            )}
          </table>
        </div>
      )}

      {pages > 1 && !printAll && (
        <nav className="pager no-print" aria-label="Table pages">
          <button type="button" className="btn" onClick={() => setPage(cur - 1)} disabled={cur === 0}>
            Previous
          </button>
          <span>
            Rows {fmtUnits(cur * pageSize + 1)}–{fmtUnits(Math.min(sorted.length, (cur + 1) * pageSize))} of{" "}
            {fmtUnits(sorted.length)}
          </span>
          <button type="button" className="btn" onClick={() => setPage(cur + 1)} disabled={cur >= pages - 1}>
            Next
          </button>
        </nav>
      )}
    </div>
  );
}
