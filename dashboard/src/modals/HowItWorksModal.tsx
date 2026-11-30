import { Modal } from "../components/Modal";
import { useDashboard } from "../data";
import { useModalNav } from "../modalNav";

const STEPS = [
  {
    title: "Read sales history",
    text: "Each day: every item's sales, prices and the calendar (weekends, holidays, events), going back several years.",
  },
  { title: "Forecast 4 weeks ahead", text: "Expected units for every item, for each of the next 28 days." },
  {
    title: "Add a likely range",
    text: "A low and a high figure per day. In testing, real sales fell inside it on about 8 days in 10.",
  },
  {
    title: "Work out the order",
    text: "Take the high end of the range over delivery time plus the days to the next order, then subtract stock on hand and on order. A second model estimates each item's chance of running out within 7 days.",
  },
  {
    title: "Check daily, retrain weekly",
    text: "Yesterday's forecast is compared with what sold; unusual days and shifts in buying are flagged. Once a week a fresh version is trained and kept only if it does better.",
  },
];

const GLOSSARY: [string, string][] = [
  ["Expected", "The single most likely number of units sold."],
  ["Likely range", "Low-to-high span that held on about 8 days in 10 in testing."],
  ["Busy", "The high end of the range. Orders are sized on it so a busier stretch is covered."],
  ["Order qty", "Busy sales until the delivery after next, less stock on hand and on order, rounded up."],
  ["Cover", "Days the stock on hand lasts at expected sales."],
  ["Likely / Watch / OK", "50%+ / 25–50% / under 25% chance of selling out within 7 days."],
  ["Simple stock check", "Yes/no: does stock cover expected sales until the next delivery?"],
  ["Sales pattern", "Items grouped by how they sell, e.g. fast, steady sellers or slow, occasional ones."],
  ["Unusual day", "A day far outside the normal pattern, left out of training so it doesn't skew the forecast."],
  ["Simple method", "Forecasting each day as the same weekday last week; the yardstick for accuracy."],
];

export function HowItWorksModal() {
  const { leadDays, reviewDays } = useDashboard();
  const nav = useModalNav();
  return (
    <Modal title="How it works" subtitle="Past sales become a forecast for every item; the forecast becomes an order" onClose={nav.close}>
      <div className="mgrid">
        <section className="panel span-7">
          <h3 className="panel__title">Five steps, every day</h3>
          <ol className="steps">
            {STEPS.map((s) => (
              <li key={s.title} className="step">
                <h4 className="step__title">{s.title}</h4>
                <p>{s.text}</p>
              </li>
            ))}
          </ol>
        </section>
        <section className="panel span-5">
          <h3 className="panel__title">Assumptions</h3>
          <ul className="plain-list">
            <li>Suppliers deliver {leadDays} days after an order is placed.</li>
            <li>Orders are placed once every {reviewDays} days.</li>
            <li>Each item started with about two weeks of its typical sales in stock.</li>
            <li>Stock on hand is simulated from recorded sales and deliveries; the sales data has no real stock counts.</li>
          </ul>
          <h3 className="panel__title">Terms</h3>
          <dl className="glossary">
            {GLOSSARY.map(([term, def]) => (
              <div key={term}>
                <dt>{term}</dt>
                <dd>{def}</dd>
              </div>
            ))}
          </dl>
        </section>
      </div>
    </Modal>
  );
}
