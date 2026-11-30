import { accuracyGain, RANGE_TARGET, rangeCoverage } from "../analytics";
import { CompareBars } from "../charts/Bars";
import { Gauge } from "../charts/Gauge";
import { TrendLines } from "../charts/TrendLines";
import { DataTable, type Column } from "../components/DataTable";
import { Modal } from "../components/Modal";
import { Empty, ErrorBox, HealthTag, Loading, Stat, Term } from "../components/ui";
import { useDashboard } from "../data";
import { fmtDateTime, fmtNum, fmtPct } from "../format";
import { useModalNav } from "../modalNav";
import type { Promotion } from "../api";
import { assessReliability } from "../reliability";
import type { Health } from "../analytics";

const TONE_HEALTH: Record<string, Health> = { green: "ok", amber: "watch", red: "act", neutral: "none" };

const promoColumns: Column<Promotion>[] = [
  { key: "when", header: "Checked", sort: (p) => p.created_at, render: (p) => fmtDateTime(p.created_at), csv: (p) => p.created_at },
  {
    key: "result",
    header: "Result",
    sort: (p) => (p.promoted ? 1 : 0),
    render: (p) => <HealthTag health={p.promoted ? "ok" : "none"} text={p.promoted ? "Replaced, new version better" : "Kept current version"} />,
    csv: (p) => (p.promoted ? "promoted" : "kept"),
  },
  {
    key: "versions",
    header: "New → live at the time",
    render: (p) => (
      <span className="mono">
        {p.candidate_version ?? "—"} → {p.live_version ?? "—"}
      </span>
    ),
    csv: (p) => `${p.candidate_version ?? ""} -> ${p.live_version ?? ""}`,
  },
  { key: "reason", header: "Reason", className: "wrap", render: (p) => p.reason ?? "—", csv: (p) => p.reason ?? "" },
];

/** How good the forecast is: backtest vs the simple method, range coverage, live error, weekly checks. */
export function AccuracyModal() {
  const { metrics } = useDashboard();
  const nav = useModalNav();
  const m = metrics.data;

  let body;
  if (metrics.loading && !m) body = <Loading />;
  else if (metrics.error) body = <ErrorBox error={metrics.error} onRetry={metrics.reload} />;
  else if (!m) body = <Empty title="No checks have run yet." />;
  else {
    const bt = m.backtest;
    const gain = accuracyGain(m);
    const cov = rangeCoverage(m);
    const rel = assessReliability(m);
    body = (
      <div className="mgrid">
        <div className="stats stats--4 span-12">
          <Stat
            label="Overall"
            value={<HealthTag health={TONE_HEALTH[rel.tone]} text={rel.verdict} />}
            note={rel.line}
          />
          <Stat
            label="More accurate than the simple method"
            value={gain == null ? "—" : fmtPct(gain)}
            note="less error on the latest 4 weeks, held back from training"
          />
          <Stat label="Inside the likely range" value={fmtPct(cov.value)} note={`target ${fmtPct(RANGE_TARGET)}, ${cov.source ?? "no"} data`} />
          <Stat label="Live model" value={<span className="mono">{m.model_version ?? "—"}</span>} note={`trained ${fmtDateTime(m.trained_at)}`} />
        </div>

        <section className="panel span-6">
          <h3 className="panel__title">Our forecast vs the simple method (lower is better)</h3>
          {bt ? (
            <>
              <h4 className="panel__sub">Error score across the whole store</h4>
              <CompareBars
                rows={[
                  { label: "Our forecast (LightGBM)", value: bt.wrmsse, text: fmtNum(bt.wrmsse), color: "var(--cat-1)" },
                  { label: "Simple method (seasonal naive)", value: bt.baseline_wrmsse, text: fmtNum(bt.baseline_wrmsse), color: "var(--cat-2)" },
                ]}
              />
              <h4 className="panel__sub">Typical daily miss per item</h4>
              <CompareBars
                rows={[
                  { label: "Our forecast (LightGBM)", value: bt.wape, text: fmtPct(bt.wape, 1), color: "var(--cat-1)" },
                  { label: "Simple method (seasonal naive)", value: bt.baseline_wape, text: fmtPct(bt.baseline_wape, 1), color: "var(--cat-2)" },
                ]}
              />
              <Term name="WRMSSE">
                Weighted error across all items and store totals, scaled so 1.0 is a naive forecast; lower is better.
              </Term>
              <Term name="WAPE">Units missed (over or under) as a share of units sold, per item per day.</Term>
              <Term name="Seasonal naive">The simple method: each day's forecast is the same weekday last week.</Term>
              <p className="note">
                These scores come from one test: the latest 4 weeks, re-run each time a new version is trained. The
                project write-up reports the average over three separate 4-week tests, so its figure can differ.
              </p>
            </>
          ) : (
            <p className="muted">No backtest yet.</p>
          )}
        </section>

        <section className="panel span-6">
          <h3 className="panel__title">Range reliability vs the 80% target</h3>
          <div className="gauges">
            <figure className="gauge-fig">
              <Gauge value={bt?.coverage ?? null} target={RANGE_TARGET} label={`Backtest: ${fmtPct(bt?.coverage)} inside the range, target 80%`} />
              <figcaption>Backtest</figcaption>
            </figure>
            <figure className="gauge-fig">
              <Gauge
                value={m.live?.coverage_28d ?? null}
                target={RANGE_TARGET}
                label={`Live, last 28 days: ${fmtPct(m.live?.coverage_28d)} inside the range, target 80%`}
              />
              <figcaption>Live, last 28 days</figcaption>
            </figure>
          </div>
          <p className="note">
            The likely range runs from the low (10th percentile) to the high (90th percentile) forecast. If it is honest,
            about 8 days in 10 land inside it. The tick marks the 80% target; the lighter band around it is ±5 points.
          </p>
          <Term name="Coverage">Share of item-days where actual sales fell inside the forecast range.</Term>
        </section>

        <section className="panel span-12">
          <h3 className="panel__title">Live error over time (lower is better)</h3>
          {m.history.length === 0 ? (
            <p className="muted">No live checks yet.</p>
          ) : (
            <div className="two">
              <TrendLines
                data={m.history}
                series={[
                  { key: "wape_7d", label: "Error, last 7 days", color: "var(--cat-1)" },
                  { key: "wape_28d", label: "Error, last 28 days", color: "var(--cat-2)" },
                ]}
                ariaLabel="Live forecast error (WAPE) over time, 7-day and 28-day windows"
              />
              <TrendLines
                data={m.history}
                series={[{ key: "coverage_28d", label: "Inside the range, last 28 days", color: "var(--cat-1)" }]}
                target={RANGE_TARGET}
                targetLabel="80% target"
                ariaLabel="Share of days inside the likely range over time, against the 80% target"
              />
            </div>
          )}
          <p className="note">
            Each day, yesterday's forecasts are compared with what sold. Item-level daily error is naturally high for slow
            sellers (selling 0 or 1 a day), so watch the direction rather than the level.
          </p>
        </section>

        <section className="panel span-12">
          <h3 className="panel__title">Weekly checks: is a newly trained version better?</h3>
          <DataTable
            rows={m.promotions}
            columns={promoColumns}
            rowKey={(p) => `${p.created_at}-${p.candidate_version}`}
            caption="Weekly model checks"
            initialSort={{ key: "when", dir: "desc" }}
            csvName="weekly-checks.csv"
            printable={false}
            empty="The first weekly check has not run yet."
          />
          <p className="note">
            Once a week a new version is trained and scored on the latest 4 weeks. It replaces the live one only if its
            error score is at least 1% lower and its range still holds 75–85% of days.
          </p>
        </section>

        <section className="panel span-12">
          <h3 className="panel__title">All checks</h3>
          <ul className="checks">
            {rel.checks.map((c) => (
              <li key={c.key}>
                <HealthTag health={TONE_HEALTH[c.tone]} text={c.label} />
                <span>{c.text}</span>
              </li>
            ))}
          </ul>
        </section>
      </div>
    );
  }

  return (
    <Modal title="Forecast accuracy" subtitle="How close the forecasts are, and how they are checked" onClose={nav.close}>
      {body}
    </Modal>
  );
}
