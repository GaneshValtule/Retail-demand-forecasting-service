import { Navigate, Route, Routes, useLocation, useParams } from "react-router-dom";
import Dashboard from "./Dashboard";
import { DashboardProvider } from "./data";
import { modalSearch, type ModalTarget } from "./modalNav";

/** Old multi-page URLs land on the one page with the matching analysis open (keeps ?store=). */
function ToModal({ target }: { target: ModalTarget | null }) {
  const { search } = useLocation();
  return <Navigate replace to={{ pathname: "/", search: modalSearch(search, target) }} />;
}

function ToSku() {
  const { itemId = "" } = useParams();
  return <ToModal target={itemId ? { view: "sku", id: itemId } : { view: "risk", band: "all" }} />;
}

export default function App() {
  return (
    <DashboardProvider>
      <Routes>
        <Route index element={<Dashboard />} />
        <Route path="order" element={<ToModal target={{ view: "order" }} />} />
        <Route path="reorder" element={<ToModal target={{ view: "order" }} />} />
        <Route path="products" element={<ToModal target={{ view: "risk", band: "all" }} />} />
        <Route path="products/:itemId" element={<ToSku />} />
        <Route path="reliability" element={<ToModal target={{ view: "accuracy" }} />} />
        <Route path="how-it-works" element={<ToModal target={{ view: "how" }} />} />
        <Route path="health" element={<ToModal target={{ view: "health" }} />} />
        <Route path="*" element={<ToModal target={null} />} />
      </Routes>
    </DashboardProvider>
  );
}
