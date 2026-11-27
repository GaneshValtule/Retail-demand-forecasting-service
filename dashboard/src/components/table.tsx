import type { SortDir } from "../hooks";

export function SortTh<K extends string | number | symbol>({
  label,
  sortKey,
  activeKey,
  dir,
  onSort,
  numeric,
}: {
  label: string;
  sortKey: K;
  activeKey: K;
  dir: SortDir;
  onSort: (k: K) => void;
  numeric?: boolean;
}) {
  const active = sortKey === activeKey;
  return (
    <th
      scope="col"
      className={numeric ? "num" : undefined}
      aria-sort={active ? (dir === "asc" ? "ascending" : "descending") : "none"}
    >
      <button type="button" className={`sort${active ? " sort--active" : ""}`} onClick={() => onSort(sortKey)}>
        {label}
        <span className="sort__arrow" aria-hidden="true">
          {active ? (dir === "asc" ? "↑" : "↓") : ""}
        </span>
      </button>
    </th>
  );
}
