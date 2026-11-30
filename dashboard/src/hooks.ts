import { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";

export interface ApiState<T> {
  data: T | null;
  error: Error | null;
  loading: boolean;
  reload: () => void;
}

/**
 * Runs `fn` whenever `deps` change (and `enabled` is true), aborting stale requests.
 */
export function useApi<T>(
  fn: (signal: AbortSignal) => Promise<T>,
  deps: ReadonlyArray<unknown>,
  enabled = true,
): ApiState<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!enabled) {
      setLoading(false);
      return;
    }
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    fn(ctrl.signal)
      .then((d) => {
        if (!ctrl.signal.aborted) {
          setData(d);
          setLoading(false);
        }
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        setData(null);
        setError(e instanceof Error ? e : new Error(String(e)));
        setLoading(false);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload };
}

/** The selected store lives in the URL query (?store=CA_1). */
export function useStore(): [string | null, (store: string) => void] {
  const [params, setParams] = useSearchParams();
  const store = params.get("store");
  const setStore = useCallback(
    (s: string) => {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set("store", s);
          return next;
        },
        { replace: false },
      );
    },
    [setParams],
  );
  return [store, setStore];
}

/** Read/write a single query-string parameter, preserving the others. */
export function useQueryParam(name: string): [string, (value: string) => void] {
  const [params, setParams] = useSearchParams();
  const value = params.get(name) ?? "";
  const setValue = useCallback(
    (v: string) => {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (v) next.set(name, v);
          else next.delete(name);
          return next;
        },
        { replace: true },
      );
    },
    [name, setParams],
  );
  return [value, setValue];
}

export type SortDir = "asc" | "desc";

function compareValues(a: unknown, b: unknown): number {
  if (a == null && b == null) return 0;
  if (a == null) return 1;
  if (b == null) return -1;
  if (typeof a === "number" && typeof b === "number") return a - b;
  if (typeof a === "boolean" && typeof b === "boolean") return Number(a) - Number(b);
  return String(a).localeCompare(String(b), undefined, { numeric: true });
}

export function useSort<T, K extends keyof T>(
  rows: T[],
  initialKey: K,
  initialDir: SortDir = "desc",
  /** Secondary ordering applied when the primary key ties. */
  tiebreak?: (a: T, b: T) => number,
) {
  const [key, setKey] = useState<keyof T>(initialKey);
  const [dir, setDir] = useState<SortDir>(initialDir);

  const sorted = useMemo(() => {
    const out = rows.slice();
    out.sort((ra, rb) => {
      const va = ra[key];
      const vb = rb[key];
      // Nulls always sort last, regardless of direction.
      if (va == null || vb == null) {
        const n = compareValues(va, vb);
        return n === 0 && tiebreak ? tiebreak(ra, rb) : n;
      }
      const c = compareValues(va, vb);
      if (c === 0) return tiebreak ? tiebreak(ra, rb) : 0;
      return dir === "asc" ? c : -c;
    });
    return out;
  }, [rows, key, dir, tiebreak]);

  const toggle = useCallback(
    (k: keyof T) => {
      if (k === key) {
        setDir((d) => (d === "asc" ? "desc" : "asc"));
      } else {
        setKey(k);
        const sample = rows.find((r) => r[k] != null)?.[k];
        setDir(typeof sample === "string" ? "asc" : "desc");
      }
    },
    [key, rows],
  );

  return { sorted, key, dir, toggle };
}

export function useDocumentTitle(title: string): void {
  useEffect(() => {
    document.title = title ? `${title} – Retail Demand Forecast` : "Retail Demand Forecast";
  }, [title]);
}
