import { useStoreData } from "../components/Layout";
import { Lead, PageHead, Section } from "../components/ui";
import { useDocumentTitle } from "../hooks";

const STEPS = [
  {
    title: "Read sales history",
    text: "Each day: every item's sales, prices and the calendar (weekends, holidays, events), going back several years.",
  },
  {
    title: "Forecast 4 weeks ahead",
    text: "Expected units for every item, for each of the next 28 days.",
  },
  {
    title: "Add a range",
    text: "A low and a high figure per day. In testing, real sales fell inside it on about 8 days in 10.",
  },
  {
    title: "Work out the order",
    text: "Take the high end of the range over delivery time plus the days to the next order, then subtract stock on hand and on order.",
  },
  {
    title: "Check daily, retrain weekly",
    text: "Yesterday's forecast is compared with what sold; unusual days and shifts in buying are flagged. Once a week a fresh version is trained and kept only if it does better.",
  },
];

const GLOSSARY: [string, string][] = [
  ["Expected", "The single most likely number of units sold."],
  ["Range", "Low-to-high span that held on about 8 days in 10 in testing."],
  ["Busy", "The high end of the range. Orders are sized on it so a busier stretch is covered."],
  ["Order qty", "Busy sales until the delivery after next, less stock on hand and on order."],
  ["Cover", "Days the stock on hand lasts at expected sales."],
  ["Likely short", "50% or higher chance of selling out within 7 days. Until that prediction runs, a simple stock check sets the flag."],
  ["Watch", "25–50% chance of selling out within 7 days."],
  ["Sales pattern", "Items grouped by how they sell, e.g. fast, steady sellers or slow, occasional ones."],
  ["Unusual day", "A day far outside the normal pattern, left out of training so it doesn't skew the forecast."],
];

export default function HowItWorks() {
  useDocumentTitle("How the figures are worked out");
  const { recs } = useStoreData();
  const lead = recs.data?.lead_time_days ?? 3;
  const review = recs.data?.review_days ?? 7;

  return (
    <div className="page page--prose">
      <PageHead title="How the figures are worked out" />
      <Lead
        lines={[
          { text: "Past sales become a forecast for every item; the forecast becomes an order quantity." },
        ]}
      />

      <Section label="Steps">
        <ol className="steps">
          {STEPS.map((s) => (
            <li key={s.title} className="step">
              <h3 className="step__title">{s.title}</h3>
              <p>{s.text}</p>
            </li>
          ))}
        </ol>
      </Section>

      <Section label="Assumptions">
        <ul className="plain-list">
          <li>Suppliers deliver {lead} days after an order is placed.</li>
          <li>Orders are placed once every {review} days.</li>
          <li>Each item started with about two weeks of its typical sales in stock.</li>
          <li>Stock on hand is tracked from recorded sales and deliveries.</li>
        </ul>
      </Section>

      <Section label="Terms">
        <dl className="glossary">
          {GLOSSARY.map(([term, def]) => (
            <div key={term}>
              <dt>{term}</dt>
              <dd>{def}</dd>
            </div>
          ))}
        </dl>
      </Section>
    </div>
  );
}
