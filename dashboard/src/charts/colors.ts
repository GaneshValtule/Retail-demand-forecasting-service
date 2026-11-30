// Colour roles (CSS variables defined in styles.css for light and dark). Categorical slots follow the
// entity, never its rank; risk bands are an ordered scale (red → amber → neutral grey), always labelled.
import type { Band } from "../analytics";

export const CAT_COLOR: Record<string, string> = {
  FOODS: "var(--cat-1)",
  HOBBIES: "var(--cat-2)",
  HOUSEHOLD: "var(--cat-3)",
};

export const catColor = (catId: string) => CAT_COLOR[catId] ?? "var(--muted)";

export const BAND_COLOR: Record<Band, string> = {
  likely: "var(--risk-likely)",
  watch: "var(--risk-watch)",
  ok: "var(--risk-ok)",
};
