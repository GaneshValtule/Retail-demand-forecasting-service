// Modal state lives in the URL query (?view=sku&id=FOODS_3_167), so every analysis is deep-linkable
// and the browser back button closes it. Opening pushes a history entry; closing goes back when the
// modal was opened in-app, or strips the query when the page was entered on a deep link.
import { useCallback } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";

export type ModalView =
  | "sku"
  | "dept"
  | "cat"
  | "risk"
  | "cover"
  | "segment"
  | "order"
  | "sales"
  | "accuracy"
  | "health"
  | "stockout"
  | "how";

export const MODAL_KEYS = ["view", "id", "band"] as const;

export interface ModalTarget {
  view: ModalView;
  id?: string;
  band?: string;
}

interface NavState {
  modalDepth?: number;
}

export function modalSearch(current: string, t: ModalTarget | null): string {
  const next = new URLSearchParams(current);
  for (const k of MODAL_KEYS) next.delete(k);
  if (t) {
    next.set("view", t.view);
    if (t.id) next.set("id", t.id);
    if (t.band) next.set("band", t.band);
  }
  const s = next.toString();
  return s ? `?${s}` : "";
}

export function useModalNav() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const location = useLocation();
  const depth = (location.state as NavState | null)?.modalDepth ?? 0;

  const open = useCallback(
    (t: ModalTarget) => {
      navigate({ pathname: "/", search: modalSearch(location.search, t) }, { state: { modalDepth: depth + 1 } });
    },
    [navigate, location.search, depth],
  );

  /** Swap the current modal's parameters without a new history entry (tabs inside a modal). */
  const replace = useCallback(
    (t: ModalTarget) => {
      navigate({ pathname: "/", search: modalSearch(location.search, t) }, { replace: true, state: location.state });
    },
    [navigate, location.search, location.state],
  );

  const close = useCallback(() => {
    if (depth > 0) navigate(-1);
    else navigate({ pathname: "/", search: modalSearch(location.search, null) }, { replace: true });
  }, [navigate, depth, location.search]);

  return {
    view: (params.get("view") as ModalView | null) ?? null,
    id: params.get("id") ?? "",
    band: params.get("band") ?? "",
    open,
    replace,
    close,
  };
}
