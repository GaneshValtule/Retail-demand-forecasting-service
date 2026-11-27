# Retail demand forecasting service – project spec

Nov 26, 2026

## Overview

The service forecasts daily unit sales for every product in a store 28 days ahead and turns each forecast into a reorder recommendation. A store or inventory manager opens a web dashboard to see what will sell, which products are at risk of running out, and how much to order.

Four things separate it from a model in a notebook:

- **Forecast ranges.** Each day gets a low, median, and high value, so decisions can account for uncertainty.
- **Decisions, not only predictions.** The forecast range feeds a reorder rule, and a simulation measures how many stockouts that rule avoids.
- **Production behaviour.** Data arrives day by day, the model retrains on a schedule, and a new model is promoted only if it beats the current one.
- **A public benchmark.** Accuracy is scored with the official M5 competition metric and compared against a simple baseline.

Stack: Python, LightGBM, FastAPI, React, Docker, AWS.

## Data

M5 Forecasting dataset (Kaggle): daily Walmart unit sales for 3,049 products in 10 stores across CA, TX, WI. 30,490 product-store series, up to 1,941 days, Jan 2011 – mid-2016.

| File | What it holds |
|---|---|
| sales_train_evaluation.csv | Daily unit sales per product and store, one column per day |
| sell_prices.csv | Weekly selling price per product and store |
| calendar.csv | Dates, weekdays, events and holidays, SNAP days per state |

- **Start small.** Build everything on one store first (3,049 series). Scale to all 10 stores only after the pipeline runs end to end, because the full hierarchy is needed for the official metric.
- **Simulate a live feed.** Hold back the last 90 days. A scheduled job releases them one day at a time into raw storage, and the pipeline ingests, validates, and appends each day.
- **Validate every load.** Check the schema, missing dates, negative sales, and products with no price. Reject a bad day and log it instead of training on it.
- **Storage.** Raw files and model artifacts go to S3, processed features to Parquet, forecasts and recommendations to Postgres.

## Modelling

One LightGBM model, trained across all products, predicts daily units for the next 28 days as a low, median, and high value. Judged against a seasonal naive baseline using time-based backtests.

**Features.** Every feature for a forecast day uses only data at least 28 days older.

| Group | Features |
|---|---|
| Lagged sales | Sales 28, 35, 42, 56 days earlier |
| Rolling statistics | Mean and std over 7, 28, 56 days, computed on lagged sales |
| Price | Current price, change from last week, price relative to product's own average and to its department |
| Calendar | Weekday, week of month, month, events and holidays, SNAP days |
| Identity | Product, department, category, store as categorical |
| Lifecycle | Days since first sale, share of zero-sale days so far |

**Models.** Point: LightGBM Tweedie. Range: three LightGBM quantile models at 10/50/90%. Baselines: seasonal naive (same weekday last week) and 28-day moving average.

**Validation.** Rolling backtest, three folds; each trains on all data before a cut-off and tests on the next 28 days. Never random splits.

**Metrics.** WRMSSE (official M5, 12 levels); WAPE; interval coverage (share of actuals within q10–q90, target 80%).

**Error analysis.** By category, fast vs slow sellers, event weeks, short-history products. Write up where the model fails and what was tried.

## Decision layer

Reorder rule: `order = max(0, sum_{d=1..L+R} q90_d - on_hand - on_order)`; L = lead time (days), R = review period.

Stockout flag: on hand < q90 demand over the lead time.

Simulation: replay the 90 held-back days twice with the same rule — LightGBM forecasts vs seasonal naive baseline. Compare stockout days (product-days where demand exceeded stock), service level (share of demand met), average inventory held (units/day).

Assumptions (configurable, state in README): starting stock per product, lead time 3 days, review every 7 days.

## System design

Daily batch pipeline writes forecasts to a DB; FastAPI + React dashboard read it. Docker containers on one AWS instance.

| Component | Tool | Job |
|---|---|---|
| Scheduler | cron in a container | Releases one day of data, starts pipeline, starts weekly retraining |
| Ingest and validate | Python, pandas | Loads new day, runs checks, appends to raw storage |
| Feature build | pandas, Parquet | Lag, price, calendar features without leakage |
| Training | LightGBM, MLflow | Tweedie + quantile models, backtest |
| Batch forecast | Python | Scores every product for 28 days, reorder quantities |
| Forecast store | Postgres | Forecasts, recommendations, actuals, metrics |
| API | FastAPI | Serves the dashboard |
| Dashboard | React + charts | Forecasts, reorder lists, model health |
| Monitoring | custom checks | Forecast error and data drift |

Endpoints: `GET /stores`, `/items?store=`, `/forecast?store=&item=`, `/recommendations?store=`, `/metrics`, `/health`.

Dashboard pages: Overview, Product view, Reorder list (sortable, CSV export), Model health.

Deployment: Docker Compose (API, dashboard behind nginx, Postgres, MLflow, scheduler) on one EC2 instance; data/artifacts in S3; GitHub Actions deploys on merge to main. Check AWS free-tier limits.

## MLOps

Retrain every simulated week:
1. Train a candidate on all data released so far.
2. Backtest candidate and live model on the most recent 28 days.
3. Promote only if WRMSSE ≥1% lower and interval coverage within 75–85%.
4. Otherwise keep live model and log why.

Experiment tracking: each run records params, metrics, data cut-off, git commit in MLflow; registry holds live model + history.

Monitoring: WAPE over last 7 and 28 days as actuals arrive; drift of sales and price distributions vs training data; dashboard alerts on threshold breach.

Tests: leakage test (no feature for day t uses data newer than t-28), data tests, API tests (shape, unknown products), CI on every push blocking failing merges.

Reproducibility: one command starts everything with Docker Compose; pinned deps; fixed seeds.

## Evaluation

| Number | How | Where |
|---|---|---|
| Accuracy gain over baseline | WRMSSE LightGBM vs seasonal naive, mean of 3 folds | Resume 1 |
| Stockout reduction | Simulation stockout days, LightGBM vs baseline | Resume 2 |
| Inventory held | Avg units in stock per day, both runs | README |
| Interval coverage | Share of actuals in q10–q90 | README |
| API speed | p95 latency of forecast endpoint under load test | README |
| Scale | Series per run and run time | Resume 1 |

Leaderboard comparison only valid for all 10 stores and the final 28 days.

## Definition of done

- [ ] Backtest shows LightGBM beating seasonal naive on WRMSSE across all three folds
- [ ] Interval coverage between 75% and 85%
- [ ] Simulation reports stockout days and inventory for both runs
- [ ] Daily feed, weekly retraining, promotion rule run without manual steps
- [ ] Dashboard live at a public link, load test results recorded
- [ ] All tests pass in CI
- [ ] README has architecture diagram, results, assumptions, known weaknesses

---

# v2 additions (Nov 26, 2026) — supersede v1 where they conflict

The service also predicts which products will run out of stock. It combines four ML models:

| Model | Type | Job |
|---|---|---|
| Sales forecast | Regression (LightGBM Tweedie + quantile) | Daily units as low / median / high |
| Stockout risk | Classification (LightGBM) | Will the product sell out within 7 days? |
| Product segmentation | Clustering (K-means) | Groups products by demand pattern |
| Anomaly detection | Isolation Forest | Flags unusual sales in each day's data before training |

Stack adds scikit-learn and Optuna.

**Supporting models**
- *Segmentation:* K-means on average demand, share of zero-sale days, variability. Report error per segment; test whether a separate model per segment beats one global model. Each product's segment is a feature.
- *Anomaly detection:* Isolation Forest on each day's load flags unusual spikes/drops before they reach training. Flagged days show on the Model health page.
- *Hyperparameter tuning:* Optuna inside the rolling backtest; report gain over default settings.

**Stockout-risk classifier** (one regression + one classification model)
- Target: 1 if the product's stock reaches zero within 7 days, taken from the inventory simulation in the Decision layer.
- Features: forecast range, days of stock cover (on hand / forecast demand), recent sales trend, price changes, upcoming events, product segment.
- Models: LightGBM classifier vs logistic regression baseline, class weights (stockouts are rare).
- Validation: same time-based folds as the forecast; never trains on later days.
- Metrics: precision, recall, PR-AUC, recall among the 50 highest-risk products per store.
- Use: predicted probability ranks the at-risk list on the dashboard; compared against the reorder rule's simple flag.

**System changes**
- Ingest: data checks + anomaly detection. Feature build: + product segment. Training: LightGBM, Optuna, MLflow; trains + tunes forecast models and the stockout classifier. Batch forecast: 28-day forecast, then stockout risk and reorder quantities. Postgres also holds risk scores.
- Dashboard: Product view shows stockout risk; Reorder list ranked by stockout risk; Model health shows flagged anomalies.

**Evaluation adds:** stockout prediction quality — PR-AUC of classifier vs logistic regression and recall in top 50 per store (README).

Resume bullet 2: "Added a stockout-risk classifier and reorder recommendations that cut simulated stockout days by [Y]%, deployed on AWS as a FastAPI and React service with weekly retraining and drift monitoring."

**Definition of done adds:**
- [ ] Stockout classifier beats logistic regression on the precision-recall score
- [ ] Segmentation and anomaly detection run inside the pipeline

Week 2 adds tuning, segmentation, anomaly detection. Week 3 adds training the stockout classifier on the simulation output.
