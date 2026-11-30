import { useMemo } from "react";
import { ruleAgreement } from "../analytics";
import { CompareBars } from "../charts/Bars";
import { Modal } from "../components/Modal";
import { Empty, ErrorBox, Loading, Stat, Term } from "../components/ui";
import { useDashboard } from "../data";
import { fmtNum, fmtPct, fmtUnits } from "../format";
import { useModalNav } from "../modalNav";

/** How good the "chance of running out" prediction is, and how it compares with the simple stock check. */
export function StockoutModal() {
  const { metrics, allRows, store } = useDashboard();
  const nav = useModalNav();
  const agree = useMemo(() => ruleAgreement(allRows), [allRows]);
  const m = metrics.data;
  const risk = m?.risk ?? null;

  let body;
  if (metrics.loading && !m) body = <Loading />;
  else if (metrics.error) body = <ErrorBox error={metrics.error} onRetry={metrics.reload} />;
  else if (!risk) body = <Empty title="The stockout prediction has not been trained yet. The simple stock check is used meanwhile." />;
  else {
    const better = risk.pr_auc != null && risk.baseline_pr_auc != null ? risk.pr_auc / risk.baseline_pr_auc - 1 : null;
    body = (
      <div className="mgrid">
        <p className="lead span-12">
          For every item, a model estimates the chance it sells out within the next 7 days, from stock on hand, recent
          sales and the forecast. It was trained and tested on simulated stock levels (3-day delivery, weekly ordering).
        </p>
        <div className="stats stats--3 span-12">
          <Stat
            label="Ranking quality (PR-AUC)"
            value={fmtNum(risk.pr_auc, 2)}
            note={better != null ? `${fmtPct(Math.abs(better))} ${better >= 0 ? "better" : "worse"} than the simpler model` : undefined}
          />
          <Stat
            label="Run-outs caught in each store's top 50"
            value={fmtPct(risk.recall_top50)}
            note="share of real run-outs among the 50 items flagged first"
          />
          <Stat label="Items scored today" value={fmtUnits(allRows.filter((r) => r.riskProb != null).length)} note={`store ${store}`} />
        </div>

        <section className="panel span-6">
          <h3 className="panel__title">Ranking quality, higher is better</h3>
          <CompareBars
            max={1}
            rows={[
              { label: "Our model (LightGBM)", value: risk.pr_auc, text: fmtNum(risk.pr_auc, 3), color: "var(--cat-1)" },
              { label: "Simpler model (logistic regression)", value: risk.baseline_pr_auc, text: fmtNum(risk.baseline_pr_auc, 3), color: "var(--cat-2)" },
            ]}
          />
          <p className="note">
            The simple stock check gives a yes/no answer rather than a chance, so it has no ranking score; the table on
            the right compares it with the model on today's items instead.
          </p>
          <Term name="PR-AUC">
            How well the model puts items that really run out at the top of the list, from 0 to 1; a random list scores
            about the share of items that run out.
          </Term>
          <Term name="Recall in top 50">Of all items that really ran out, the share that were among the 50 flagged first.</Term>
        </section>

        <section className="panel span-6">
          <h3 className="panel__title">Prediction vs simple stock check, today</h3>
          {agree.compared === 0 ? (
            <p className="muted">No items have both a prediction and a stock check yet.</p>
          ) : (
            <table className="table table--matrix">
              <caption className="sr-only">Items by prediction (likely or not) and simple stock check (at risk or OK)</caption>
              <thead>
                <tr>
                  <td />
                  <th scope="col" className="num">
                    Stock check: at risk
                  </th>
                  <th scope="col" className="num">
                    Stock check: OK
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Prediction: likely (50%+)</th>
                  <td className="num strong">{fmtUnits(agree.both)}</td>
                  <td className="num">{fmtUnits(agree.modelOnly)}</td>
                </tr>
                <tr>
                  <th scope="row">Prediction: under 50%</th>
                  <td className="num">{fmtUnits(agree.ruleOnly)}</td>
                  <td className="num">{fmtUnits(agree.neither)}</td>
                </tr>
              </tbody>
            </table>
          )}
          <p className="note">
            Items in the top-right cell are flagged only by the prediction: stock looks enough on paper, but recent sales
            suggest it may not last. Bottom-left are flagged only by the stock check.
          </p>
          <div className="btnrow">
            <button type="button" className="btn" onClick={() => nav.open({ view: "risk", band: "likely" })}>
              See items likely to run out
            </button>
          </div>
        </section>
      </div>
    );
  }

  return (
    <Modal title="Stockout warnings" subtitle="How the chance of running out is predicted and how well it works" onClose={nav.close}>
      {body}
    </Modal>
  );
}
