# Retail demand forecasting service

Forecasts daily unit sales for every product in a Walmart store (M5 dataset) 28 days ahead as a
low / median / high range, turns the range into reorder quantities, predicts which products will
run out of stock within a week, and serves it all to a plain-language web dashboard for store
managers. It runs as a daily batch system: a scheduler releases one new day of sales at a time,
validates it, screens it for anomalies, retrains weekly and promotes a new model only if it beats
the live one on a fair backtest. Python, LightGBM, scikit-learn, Optuna, MLflow, Postgres, FastAPI,
React, Docker Compose, AWS (S3 + CloudFront, optional EC2), GitHub Actions.

**Live site:** <https://retail-forecast.ganesh-valtule.in> *(after setup)* - a static snapshot
of the dashboard, refreshed weekly by GitHub Actions (see [Deployment](#deployment)).

| Model | Type | Job |
|---|---|---|
| Sales forecast | LightGBM Tweedie (point) + 3 quantile models (q10/q50/q90), calibrated | Daily units for 28 days as low / median / high |
| Stockout risk | LightGBM binary classifier (vs logistic-regression baseline) | P(product sells out within 7 days) - ranks the order list |
| Product segmentation | K-means on mean demand, zero-sale share, variability | Demand segment per product (feature + error breakdown) |
| Anomaly detection | Isolation Forest + effect-size rule | Flags unusual item-days / store-days in each day's load and keeps them out of training |

## Architecture

```mermaid
flowchart LR
  subgraph sched["scheduler container (supercronic, one tick = one simulated day)"]
    feed["release next held-back day<br/>(simulated live feed)"] --> ingest["ingest + validate<br/>schema, gaps, negatives, prices"]
    ingest --> anom["anomaly detection<br/>Isolation Forest"]
    anom --> feat["features<br/>lags >= 28 d, prices, calendar, segment"]
    feat --> train["weekly retrain<br/>LightGBM point + quantiles, Optuna params,<br/>stockout classifier"]
    train --> promo{"promotion check<br/>backtest vs live twin"}
    promo --> reg[("model registry<br/>+ MLflow")]
    feat --> batch["batch forecast 28 d<br/>+ stockout risk + reorder qty"]
    reg --> batch
    batch --> mon["monitoring<br/>live WAPE, coverage, PSI drift"]
  end
  batch --> pg[("Postgres<br/>forecasts, recommendations,<br/>actuals, metrics, anomalies")]
  mon --> pg
  anom --> pg
  promo --> pg
  pg --> api["FastAPI<br/>/stores /items /forecast<br/>/recommendations /overview /metrics"]
  api --> nginx["nginx + React dashboard"]
  ingest -. raw + rejected files .-> s3[("S3")]
  reg -. model artifacts .-> s3
```

Five containers (`docker-compose.yml`): `postgres`, `mlflow`, `api`, `scheduler`, `dashboard`.
Data and artifacts live in a Docker volume and are mirrored to S3 when `S3_BUCKET` is set.
That is the full stack (locally, or on EC2 for live demos).

**Public deployment: static snapshot.** The always-on site runs the same pipeline once a day in
GitHub Actions (SQLite instead of Postgres) and publishes the API's answers as static JSON, so
AWS only stores and serves files:

```mermaid
flowchart LR
  cron["GitHub Actions<br/>weekly, Mon 03:17 UTC"] --> pull["restore state<br/>(S3 state/)"]
  pull --> tick["tick: next day,<br/>retrain weekly, forecast"]
  tick --> export["export-snapshot<br/>FastAPI app in-process -><br/>one JSON per API response"]
  export --> build["dashboard build<br/>VITE_DATA_MODE=static"]
  build --> s3[("S3 site/<br/>private")]
  tick -. save state .-> state[("S3 state/<br/>private")]
  s3 -- "Origin Access Control" --> cf["CloudFront<br/>HTTPS, custom domain"]
  cf --> browser["static dashboard<br/>(same React app)"]
```


## Quick start

Requirements: Docker with Compose v2 (4 GB RAM for one real store; 2 GB is enough for the demo).

```sh
cp .env.example .env            # defaults work as is
RF_DEMO=1 docker compose up -d --build     # demo: synthetic M5-format data, ready in ~2 min
```

PowerShell: `$env:RF_DEMO=1; docker compose up -d --build`. `make demo` does the same.

| URL | What |
|---|---|
| http://localhost:8080 | Dashboard |
| http://localhost:8000/docs | API (OpenAPI docs; bound to 127.0.0.1, the dashboard proxies `/api/`) |
| http://localhost:5000 | MLflow (bound to 127.0.0.1) |

The scheduler bootstraps on first start (prepare data, train, first forecast), then runs one tick
every `TICK_SCHEDULE` (default 10 min). Fast-forward instead of waiting:
`docker compose exec scheduler python -m retail_forecast tick --days 15`.

**Real M5 data.** Put `sales_train_evaluation.csv`, `sell_prices.csv` and `calendar.csv` from
[Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) in `./data/m5`
(or set `KAGGLE_USERNAME`/`KAGGLE_KEY` in `.env`, accept the competition rules once, and the
scheduler downloads them). Then in `.env`:

```sh
RF_DEMO=0
M5_HOST_DIR=./data/m5
RF_STORES=CA_1                  # one store (3,049 series); "all" = 30,490 series
TICK_SCHEDULE="*/30 * * * *"    # a real-data tick with a weekly retrain takes minutes
RF_FORCE_BOOTSTRAP=1            # once, to rebuild an existing volume; any new value forces again
```

and `docker compose up -d`. The one-store bootstrap takes ~30 min at 2 LightGBM threads.

**Static snapshot (what the public site serves).** Export every dashboard API response from
the running stack as JSON, build the dashboard in static mode and preview it:

```sh
docker compose exec scheduler python -m retail_forecast export-snapshot --out /app/data/reports/snapshot/data
cd dashboard && npm ci && VITE_DATA_MODE=static npm run build
cp -r ../data/reports/snapshot/data dist/data && npx vite preview     # http://localhost:4173
```

(One store: ~3,050 files, ~17 MB, about a minute.) The weekly cloud version of this is
[deploy/aws-snapshot](deploy/aws-snapshot/README.md).

Offline evaluation (reports land in `./data/reports`):

```sh
docker compose run --rm scheduler python -m retail_forecast backtest        # 3-fold WRMSSE
docker compose run --rm scheduler python -m retail_forecast error-analysis
docker compose run --rm scheduler python -m retail_forecast simulate        # 90-day replay
docker compose run --rm scheduler python -m retail_forecast simulate --frontier  # equal-inventory comparison
docker compose run --rm scheduler python -m retail_forecast stockout        # classifier PR-AUC
docker compose run --rm scheduler python -m retail_forecast segment --experiment
docker compose run --rm scheduler python -m retail_forecast tune --trials 30
docker compose exec api python scripts/loadtest.py                          # p95 of /forecast
```

## Dashboard ("Sales & Stock Planner")

Written for store managers, no jargon by default:

* **Today** (`/`): what needs attention - products likely to run out, the store's sales outlook
  with its likely range, and alerts.
* **What to order** (`/order`): the reorder list ranked by stockout risk, sortable, CSV download.
* **Products** (`/products/:id`): 90 days of sales, the 28-day forecast band, stock on hand,
  recommended order, stockout risk and demand segment.
* **Forecast reliability** (`/reliability`): plain-language checks (is the forecast as accurate
  as usual, is the data drifting, unusual days flagged, last model update) with the technical
  metrics (WAPE, coverage, PSI, WRMSSE, PR-AUC, promotion log) behind "For analysts".
* **How this works** (`/how-it-works`): the method and assumptions in plain words.

## Results

Headline numbers are **real M5 data, store CA_1 (3,049 series)**, 2 LightGBM threads. The
synthetic column is the generated demo dataset (600 series, 1,100 days, one store); it is only
a pipeline check and its numbers say nothing about real accuracy.

| Metric | **Real M5, CA_1** (3,049 series) | Synthetic (600 series) |
|---|---|---|
| WRMSSE, 3-fold mean: LightGBM vs seasonal naive | **0.615 vs 1.261 (-51.2%)** | 0.351 vs 1.080 (-67.5%) |
| WRMSSE per fold (LightGBM / sNaive) | 0.597/1.251, 0.665/1.768, 0.582/0.763 - wins all 3 | 0.352/1.165, 0.345/1.118, 0.357/0.956 - wins all 3 |
| WRMSSE 28-day moving average | 1.025 | 0.946 |
| WAPE: LightGBM vs seasonal naive | 0.761 vs 0.925 | 0.433 vs 0.638 |
| q10-q90 coverage (target 75-85%) | **0.818** (0.790 before calibration) | 0.801 (0.775 raw) |
| **Stockout days at equal inventory** (frontier, at the baseline's 88k units/day) | **980 vs 1,076 (-8.9%)** | not run |
| **Inventory for equal stockout days** (1,076 stockout days) | **82.0k vs 88.0k units/day (-6.9%)** | not run |
| Simulated stockout days, same rule as-is (90 days): LightGBM vs baseline | 1,653 vs 1,076 (+54%, at 30% less stock) | 0 vs 9 (-100%) |
| Service level (share of demand met) | 98.5% vs 99.3% | 100.0% vs 99.99% |
| Avg inventory held (units/day) | **62,045 vs 88,037 (-29.5%)** | 16,670 vs 21,446 (-22.3%) |
| Stockout classifier PR-AUC: LightGBM vs logistic regression | **0.509 vs 0.451** (rule flag 0.269; 2.7% positives, 366k rows, 3 time folds). Live pipeline's latest classifier: 0.518 vs 0.464 | 0.062 vs 0.116 (logreg wins; 0.16% positives) |
| Recall in top 50 per store-day: LightGBM / logreg / reorder-rule flag | 0.381 / 0.349 / 0.315 (live pipeline: 0.391 / 0.361 / 0.315) | 1.00 / 1.00 / 0.95 |
| Per-segment models vs one global model (WRMSSE) | not run | 0.356 vs 0.350 (global wins) |
| Optuna, 3 trials: tuned vs default WRMSSE | not run | 0.350 vs 0.350 (defaults kept) |
| Anomalies flagged (live pipeline) | 36 item-days in the first 8 live days (3,049 series, ~0.15%) | 4 item-days in 17 days (40-series demo) |
| `/forecast` latency p95 (20 concurrent, through nginx, 30 s) | **132 ms** (216 req/s, 0 errors; 3,049 items, a model fit running alongside) | 291 ms (129 req/s, 0 errors; 40 items) |
| Time per model fit (7 boosters, 2 threads, shared host) | ~7.5 min | ~1.5 min |
| Backtest run time (3 folds) | 24 min | 5 min |

**Reading the simulation.** Run as-is, the two policies are not comparable: both order up to the sum
of q90 over lead time + review period, but the seasonal-naive q90 is much wider (coverage 0.87 vs
0.82), so the baseline holds 42% more stock and stocks out less, while LightGBM runs on 30% less
inventory. To separate forecast quality from that service/cost choice, `simulate --frontier` scales
the order-up-to level of the same rule by a safety multiplier m = 0.6 ... 2.5 for **both** sources
(forecasts computed once per review day) and traces stockout days against average inventory.
At the baseline's own operating point LightGBM has **8.9% fewer stockout days** at the same
inventory and reaches the same stockout level with **6.9% less inventory** (at LightGBM's default
inventory: 11.0% fewer). The advantage holds from lean stock up to that point (4.5-9.7% fewer
stockout days at 45k-88k units/day), but it is not uniform: with more safety stock (100k-120k
units/day) LightGBM is 3-4% *worse*, and above ~145k units both are level (99.7%+ service). So
the forecast helps most where stock is tight; the curves are traced from 11 points per policy and
are piecewise-linear. Files: `simulation_frontier.{json,csv}`.

Reports: `data/reports/real-ca1/` and `data/reports/synthetic/` (`backtest.json`,
`error_analysis.md`, `simulation.json`, `simulation_frontier.json`, `stockout.json`
(+ `stockout_live_pipeline.json`), `segmentation.md`, `tuning.json`, `loadtest.json`, `run.log`). WRMSSE here is the official 12-level M5 metric computed over one store, so it
is **not** comparable with the Kaggle leaderboard (that needs all 10 stores and the final 28 days).

**Resume bullets**

* Built a LightGBM demand-forecasting service over 3,049 product series (one M5 store, 1,941 days,
  ~7.5 min per model fit on 2 CPU threads) that cut WRMSSE by **51%** versus a seasonal-naive
  baseline across three rolling backtest folds, with calibrated 80% prediction intervals (82%
  coverage).
* Added a stockout-risk classifier (PR-AUC 0.51 vs 0.45 for logistic regression) and reorder
  recommendations that cut simulated stockout days by **9%** at equal inventory (or need **7%**
  less stock for the same stockouts) versus a seasonal-naive policy, served as a FastAPI and React
  service with weekly retraining and drift monitoring, published weekly to AWS (S3 + CloudFront)
  by a GitHub Actions pipeline at ≈ $0/month. *(AWS part pending deployment.)*

## Assumptions (configurable in `config/config.yaml`)

* Lead time **3 days**, review (ordering) every **7 days**; orders arrive at the start of day t+L.
* Starting stock per product = **14 days of cover** (ceil(14 x mean daily sales of the last 28 days)).
* **Demand = observed sales.** Unmet demand is lost, not backordered.
* Reorder rule: `order = max(0, ceil(sum q90 over the next L+R days - on_hand - on_order))`;
  stockout flag: `on_hand < sum q90 over the lead time`.
* Live feed: the last 90 days are held back and released one per tick; the model retrains every
  7 simulated days.

## Design decisions

* **Direct, non-recursive 28-day forecasting.** Every sales feature uses data at least 28 days
  old (lags 28/35/42/56, rolling stats on lag 28), so one model covers the whole horizon with no
  error feedback. Cost: it cannot use the most recent four weeks.
* **Leakage test.** `tests/test_features_leakage.py` replaces every sale after t-28 with random
  noise and asserts the features for day t (including the segment feature) do not change.
* **Calibrated intervals.** Separate q10/q50/q90 models; a per-tail scale on q10/q90 is fitted on
  the 28 days before each cut-off (3 extra boosters) to hit 80% coverage out of sample.
* **Fair promotion.** A candidate is promoted only if its WRMSSE on the last 28 days is >= 1%
  lower than the live model's *and* its coverage is within 75-85%. The live side is the live
  model's **backtest twin** (same config fitted at T-28), so the live model is never scored on
  data it was trained on. Every decision and its reason goes to the `promotions` table.
* **Anomaly exclusion.** Flagged item-days stay in the data (they are real sales) but are dropped
  as training targets; flagged days are listed on the reliability page.
* **Stockout labels from the decision layer.** The classifier's target comes from replaying the
  reorder rule with out-of-sample forecasts (forecast model fitted before the panel starts), and
  it is validated on the same time-based folds - never trained on later days.
* **Reproducibility.** Pinned dependencies (`requirements.txt`), fixed seeds, one-command start,
  every run logged to MLflow with params, metrics, data cut-off and git commit.

## Known weaknesses

* **Censored demand.** Sales are not demand: on days a product was out of stock, true demand is
  unknown. Both simulation runs undercount lost sales the same way, but absolute service levels
  are optimistic.
* **Store band = summed item quantiles.** The store-level q10/q90 on the dashboard is the sum of
  item quantiles, which overstates the width (item errors partly cancel).
* **Few stockout positives.** Stockouts are rare (2.7% of product-days on real CA_1, 0.16% on the
  synthetic set), so PR-AUC is noisy. On real data LightGBM beats logistic regression (0.509 vs
  0.451) but only finds ~38% of the next week's stockouts in its top 50; on the synthetic set
  logistic regression wins.
* **Segment feature** costs ~1-2% WRMSSE on synthetic data and per-segment models lose to one
  global model; it is kept for the error breakdown and the classifier.
* **Tuning** with 3 trials found nothing better than the defaults; a real search needs 30+ trials
  (hours on one store).
* **Public site is a weekly snapshot.** It shows the state after the last workflow run (one
  simulated day per day), not a live API; the 90-day feed then runs out and needs a
  `force_bootstrap` run to restart. The live system needs the EC2 path.
* **Single EC2 box (live demos).** Postgres, MLflow and training share one instance; no high
  availability, and a retrain slows the API.
* **Fixed alert thresholds.** Live WAPE alerts use absolute thresholds (0.90 / 1.10, calibrated to
  real CA_1); a different store mix or the synthetic demo needs other values.
* Not yet deployed; the public link and AWS numbers are pending.

## Project layout

```
config/config.yaml        all model, decision, MLOps and ML settings (documented)
src/retail_forecast/
  data/                   M5 load, synthetic generator, daily feed, validation, Kaggle download
  features/               leakage-safe feature builder
  models/                 LightGBM forecast model, baselines, calibration, registry, MLflow
  evaluation/             WRMSSE/WAPE/coverage, rolling backtest, error analysis
  decision/               reorder rule, inventory, 90-day simulation
  ml/                     segmentation, anomaly detection, stockout classifier, Optuna tuning
  pipeline/               bootstrap, daily tick, weekly retrain + promotion
  monitoring/             live error, PSI drift
  api/                    FastAPI app (read-only over Postgres)
  snapshot.py             export-snapshot: API responses -> static JSON files
  cli.py                  `python -m retail_forecast <command>`
dashboard/                React + TypeScript (Vite), nginx; static mode for the snapshot site
docker/                   entrypoints, crontab
deploy/aws-snapshot/      CloudFormation stack (S3, CloudFront, GitHub OIDC role) + guide
deploy/ec2/               full stack on EC2 (on-demand live demos): setup script, IAM policy, guide
scripts/                  dev.sh, loadtest.py, snapshot_state.sh (pipeline state <-> S3)
tests/                    pytest (synthetic data, SQLite)
```

## Testing and CI

```sh
scripts/dev.sh pytest              # 178 tests, ~70 s (Docker image rf-base:dev, 2 LightGBM threads)
make test                          # builds the base image first
```

Covers the leakage test, data validation, metrics, backtest, decision rule and simulation,
pipeline (bootstrap, ticks, retrain/promotion, restart safety), API shape and 404/422/503
behaviour, and the ML models. GitHub Actions (`.github/workflows/ci.yml`) runs the same pytest
command in the same image on every push and PR, builds the dashboard and validates/builds the
Compose stack; make `tests`, `dashboard` and `compose` required checks to block failing merges.

## Deployment

Two paths; only the first runs all the time.

**1. Static snapshot - the public site (≈ $0/month).** `.github/workflows/snapshot.yml` runs weekly
(03:17 UTC, or manually with `ticks` / `force_bootstrap`): restore the pipeline state from a private
S3 prefix, `tick`, `export-snapshot`, build the dashboard with `VITE_DATA_MODE=static`, sync it to a
private S3 bucket served by CloudFront (Origin Access Control, HTTPS, SPA routing), invalidate, save
the state. AWS access is a GitHub OIDC role limited to that bucket and distribution - no stored
keys. Infrastructure is one CloudFormation file, [deploy/aws-snapshot/stack.yml](deploy/aws-snapshot/stack.yml);
the beginner guide [deploy/aws-snapshot/README.md](deploy/aws-snapshot/README.md) covers the budget
alert, stack creation, M5 upload, repository variables, first run, costs (CloudFront always-free
tier; S3 ≈ $0.50/month in requests and storage, from credits) and teardown. **Custom domain:**
optional and free (ACM certificate in us-east-1 + a CNAME at the registrar, no Route 53); the guide
has the GoDaddy steps for <https://retail-forecast.ganesh-valtule.in> *(after setup)*.

**2. Full stack on EC2 - on-demand live demos.** The whole Compose stack (live API, Postgres,
MLflow, scheduler) on one instance that you start for a demo and stop afterwards
(≈ $0.10-0.12/hour on m7i-flex.large). Tag `v1-fullstack-ec2` and `main` both work. Guide,
instance sizing, IAM policy and security group: [deploy/ec2/README.md](deploy/ec2/README.md).
The push-to-deploy workflow (`.github/workflows/deploy.yml`) stays off unless the repository
variable `DEPLOY_ENABLED=true` is set.
