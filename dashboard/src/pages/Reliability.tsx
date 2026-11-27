import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { MetricsResponse } from "../api";
import { useStoreData } from "../components/Layout";
import { Big, Empty, ErrorBox, Loading, Note, PageHead, Section, StatusWord } from "../components/ui";
import { fmtDate, fmtDateTime, fmtDayShort, fmtNum, fmtPct } from "../format";
import { useDocumentTitle } from "../hooks";
import { assessReliability, STATUS_WORD } from "../reliability";

export default function Reliability() {
  useDocumentTitle("Forecast check");
  const { metrics } = useStoreData();

  if (metrics.loading && !metrics.data) return <Loading />;
  if (metrics.error) return <ErrorBox error={metrics.error} onRetry={metrics.reload} />;
  const m = metrics.data;
  const rel = assessReliability(m);

  return (
    <div className="page">
      <PageHead title="Forecast check" />
      <Section label="Overall">
        <Big value={<StatusWord tone={rel.tone}>{rel.verdict}</StatusWord>} />
        <p>{rel.line}</p>
      </Section>

      <Section label="Checks">
        {rel.checks.length === 0 ? (
          <Empty />
        ) : (
          <table className="sheet checks">
            <caption className="sr-only">Forecast checks</caption>
            <thead>
              <tr>
                <th scope="col">Check</th>
                <th scope="col">Result</th>
                <th scope="col" className="checks__status">
                  Status
                </th>
              </tr>
            </thead>
            <tbody>
              {rel.checks.map((c) => (
                <tr key={c.key} className={c.tone === "red" ? "row--short" : c.tone === "amber" ? "row--watch" : undefined}>
                  <th scope="row">{c.label}</th>
                  <td>{c.text}</td>
                  <td className="checks__status">
                    <StatusWord tone={c.tone}>{STATUS_WORD[c.tone]}</StatusWord>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <Note>
          Accuracy and range are measured on past weeks held back from training. "Repeating last week" means
          forecasting each day as the same weekday last week. Retraining runs weekly; a new version is kept only if it
          beats the current one.
        </Note>
      </Section>

      {m && <Technical m={m} />}
    </div>
  );
}

const TICK = { fill: "var(--ink-2)", fontSize: 12 };

function Technical({ m }: { m: MetricsResponse }) {
  const bt = m.backtest;
  const live = m.live;
  return (
    <details className="disclosure disclosure--tech">
      <summary>Technical details (for analysts)</summary>
      <div className="tech">
        <h3>Live model</h3>
        <dl className="facts">
          <div>
            <dt>Model version</dt>
            <dd className="mono">{m.model_version ?? "—"}</dd>
          </div>
          <div>
            <dt>Trained at</dt>
            <dd>{fmtDateTime(m.trained_at)}</dd>
          </div>
          <div>
            <dt>Live WAPE 7d / 28d</dt>
            <dd>
              {fmtPct(live?.wape_7d, 1)} / {fmtPct(live?.wape_28d, 1)}
            </dd>
          </div>
          <div>
            <dt>Live q10–q90 coverage 28d</dt>
            <dd>{fmtPct(live?.coverage_28d, 1)}</dd>
          </div>
        </dl>

        <h3>Backtest (LightGBM vs seasonal naive)</h3>
        {bt ? (
          <table className="table table--tech">
            <thead>
              <tr>
                <th scope="col">Metric</th>
                <th scope="col" className="num">LightGBM</th>
                <th scope="col" className="num">Seasonal naive</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>WRMSSE</td>
                <td className="num">{fmtNum(bt.wrmsse)}</td>
                <td className="num">{fmtNum(bt.baseline_wrmsse)}</td>
              </tr>
              <tr>
                <td>WAPE</td>
                <td className="num">{fmtPct(bt.wape, 1)}</td>
                <td className="num">{fmtPct(bt.baseline_wape, 1)}</td>
              </tr>
              <tr>
                <td>q10–q90 coverage (target 80%)</td>
                <td className="num">{fmtPct(bt.coverage, 1)}</td>
                <td className="num">—</td>
              </tr>
            </tbody>
          </table>
        ) : (
          <p className="quiet">No backtest yet.</p>
        )}

        <h3>Stockout classifier (LightGBM vs logistic regression)</h3>
        {m.risk ? (
          <table className="table table--tech">
            <thead>
              <tr>
                <th scope="col">Metric</th>
                <th scope="col" className="num">LightGBM</th>
                <th scope="col" className="num">Logistic regression</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>PR-AUC</td>
                <td className="num">{fmtNum(m.risk.pr_auc)}</td>
                <td className="num">{fmtNum(m.risk.baseline_pr_auc)}</td>
              </tr>
              <tr>
                <td>Recall in top 50 per store</td>
                <td className="num">{fmtPct(m.risk.recall_top50, 1)}</td>
                <td className="num">—</td>
              </tr>
            </tbody>
          </table>
        ) : (
          <p className="quiet">The stockout classifier has not run yet.</p>
        )}

        <h3>Live WAPE over time</h3>
        {m.history.length === 0 ? (
          <p className="quiet">No live metrics yet.</p>
        ) : (
          <div role="img" aria-label="Live WAPE over time, 7-day and 28-day windows">
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={m.history} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                
                <XAxis dataKey="date" tickFormatter={fmtDayShort} minTickGap={40} tick={TICK} tickLine={false} />
                <YAxis width={44} tickCount={4} tickFormatter={(v: number) => fmtPct(v)} tick={TICK} tickLine={false} axisLine={false} />
                <Tooltip formatter={(v: number) => fmtPct(v, 1)} labelFormatter={(l: string) => fmtDate(l)} />
                <Line dataKey="wape_7d" name="WAPE 7d" stroke="var(--ink)" strokeWidth={2} dot={m.history.length < 3} isAnimationActive={false} />
                <Line dataKey="wape_28d" name="WAPE 28d" stroke="var(--accent)" strokeWidth={2} dot={m.history.length < 3} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}

        <h3>Drift (PSI, latest per feature)</h3>
        {m.drift.length === 0 ? (
          <p className="quiet">No drift checks yet.</p>
        ) : (
          <table className="table table--tech">
            <thead>
              <tr>
                <th scope="col">Feature</th>
                <th scope="col" className="num">PSI</th>
                <th scope="col">Status</th>
                <th scope="col">Date</th>
              </tr>
            </thead>
            <tbody>
              {m.drift.map((r) => (
                <tr key={r.feature}>
                  <td className="mono">{r.feature}</td>
                  <td className="num">{fmtNum(r.psi)}</td>
                  <td>{r.status}</td>
                  <td>{fmtDate(r.date)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        <h3>Alerts</h3>
        {m.alerts.length === 0 ? (
          <p className="quiet">No alerts.</p>
        ) : (
          <ul className="tech-list">
            {m.alerts.map((a, i) => (
              <li key={i}>
                <strong>{a.level}</strong>: {a.message}
              </li>
            ))}
          </ul>
        )}

        <h3>Promotion history</h3>
        {m.promotions.length === 0 ? (
          <p className="quiet">No promotions yet.</p>
        ) : (
          <table className="table table--tech">
            <thead>
              <tr>
                <th scope="col">When</th>
                <th scope="col">Candidate → live</th>
                <th scope="col">Promoted</th>
                <th scope="col">Reason</th>
              </tr>
            </thead>
            <tbody>
              {m.promotions.map((p, i) => (
                <tr key={`${p.created_at}-${i}`}>
                  <td>{fmtDateTime(p.created_at)}</td>
                  <td className="mono">
                    {p.candidate_version ?? "—"} → {p.live_version ?? "—"}
                  </td>
                  <td>{p.promoted ? "yes" : "no"}</td>
                  <td className="wrap">{p.reason ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        <h3>Anomalies (Isolation Forest, last 30 days)</h3>
        {(m.anomalies ?? []).length === 0 ? (
          <p className="quiet">No anomalies flagged.</p>
        ) : (
          <table className="table table--tech">
            <thead>
              <tr>
                <th scope="col">Date</th>
                <th scope="col">Store / item</th>
                <th scope="col" className="num">Sales vs expected</th>
                <th scope="col" className="num">Score</th>
              </tr>
            </thead>
            <tbody>
              {m.anomalies.map((a, i) => (
                <tr key={`${a.date}-${a.store_id}-${a.item_id ?? "s"}-${i}`}>
                  <td>{fmtDate(a.date)}</td>
                  <td className="mono">
                    {a.store_id} / {a.item_id ?? "whole store-day"}
                  </td>
                  <td className="num">
                    {fmtNum(a.sales, 0)} vs {fmtNum(a.expected, 0)}
                  </td>
                  <td className="num">{fmtNum(a.score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </details>
  );
}
