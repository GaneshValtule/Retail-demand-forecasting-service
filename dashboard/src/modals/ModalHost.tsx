import { useEffect } from "react";
import { useDashboard } from "../data";
import { useModalNav } from "../modalNav";
import { AccuracyModal } from "./AccuracyModal";
import { DataHealthModal } from "./DataHealthModal";
import { HowItWorksModal } from "./HowItWorksModal";
import { ItemListModal } from "./ItemListModal";
import { OrderModal } from "./OrderModal";
import { SalesModal } from "./SalesModal";
import { SkuModal } from "./SkuModal";
import { SliceModal } from "./SliceModal";
import { StockoutModal } from "./StockoutModal";

const TITLES: Record<string, string> = {
  order: "Order sheet",
  sales: "Sales",
  accuracy: "Forecast accuracy",
  health: "Data health",
  stockout: "Stockout warnings",
  how: "How it works",
  risk: "Stockout risk",
  cover: "Days of cover",
  segment: "Sales patterns",
};

const BASE_TITLE = "Retail Demand Forecast";

/** Renders the modal named in the URL (?view=...). Keyed so switching views remounts focus handling. */
export function ModalHost() {
  const { view, id, band } = useModalNav();
  const { store } = useDashboard();

  useEffect(() => {
    const t = view === "sku" || view === "dept" || view === "cat" ? id : view ? TITLES[view] : "";
    document.title = t ? `${t} – ${BASE_TITLE}` : store ? `${store} – ${BASE_TITLE}` : BASE_TITLE;
  }, [view, id, store]);

  if (!view || !store) return null;
  const key = `${view}:${id}`;
  switch (view) {
    case "sku":
      return id ? <SkuModal key={key} id={id} /> : null;
    case "dept":
    case "cat":
      return id ? <SliceModal key={key} kind={view} id={id} /> : null;
    case "risk":
    case "cover":
    case "segment":
      return <ItemListModal key={view} kind={view} band={band} id={id} />;
    case "order":
      return <OrderModal key={key} />;
    case "sales":
      return <SalesModal key={key} />;
    case "accuracy":
      return <AccuracyModal key={key} />;
    case "health":
      return <DataHealthModal key={key} />;
    case "stockout":
      return <StockoutModal key={key} />;
    case "how":
      return <HowItWorksModal key={key} />;
    default:
      return null;
  }
}
