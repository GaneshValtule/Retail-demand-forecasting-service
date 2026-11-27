import { Link, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Layout } from "./components/Layout";
import { Empty } from "./components/ui";
import HowItWorks from "./pages/HowItWorks";
import Order from "./pages/Order";
import ProductDetail from "./pages/ProductDetail";
import Products from "./pages/Products";
import Reliability from "./pages/Reliability";
import Today from "./pages/Today";

function NotFound() {
  return (
    <Empty title="This page doesn't exist.">
      <Link to="/">Go to Today</Link>
    </Empty>
  );
}

/** Keeps old links (/reorder, /health) working, including the ?store= query. */
function Redirect({ to }: { to: string }) {
  const { search } = useLocation();
  return <Navigate replace to={{ pathname: to, search }} />;
}

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Today />} />
        <Route path="order" element={<Order />} />
        <Route path="products" element={<Products />} />
        <Route path="products/:itemId" element={<ProductDetail />} />
        <Route path="reliability" element={<Reliability />} />
        <Route path="how-it-works" element={<HowItWorks />} />
        <Route path="reorder" element={<Redirect to="/order" />} />
        <Route path="health" element={<Redirect to="/reliability" />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
