# Layer contracts

Several agents build this repo in parallel, one per layer. This file is the
agreement between them. Code to these signatures; if you must change one,
record it under "Change log" at the bottom so the integration agent can
reconcile.

Spec: `docs/SPEC.md`. Package: `src/retail_forecast`. Python 3.12, pandas 3,
numpy 2, LightGBM 4.7, SQLAlchemy 2.1 (see `requirements.txt`).

## Running code (Docker only, no local venv)

Image `rf-base:dev` has all dependencies. Repo is mounted at `/app`:

```sh
scripts/dev.sh pytest tests/test_x.py
RF_DATA_DIR=/app/data/<private-dir> RF_RAW_DIR=/app/data/<private-dir>/m5 scripts/dev.sh python -m ...
```

Agents run concurrently: always use a private `RF_DATA_DIR` under `data/`
(e.g. `data/tmp-decision`) and pytest `tmp_path` in tests. Never delete
another agent's directory. Do not run git commands. Keep tests fast (whole
suite < 2 min): synthetic data, `num_boost_round` ~30.

## Shared fixtures (`tests/conftest.py`, owned by the data agent)

* `cfg(tmp_path)` → `Config` with `RF_DATA_DIR=tmp_path`, `m5_dir=tmp_path/m5`,
  stores `["CA_1", "TX_1"]`, `holdout_days=60`, `num_boost_round=30`,
  `train_window_days=365`, `DATABASE_URL=sqlite:///tmp_path/test.db`, no MLflow.
* `prepared(cfg)` → `cfg` after `synthetic.generate(n_days=700, items_per_dept=4)` + `store.prepare`.
* `ds(prepared)` → `load_dataset(prepared)` (history only).
* `ds_full(prepared)` → `load_dataset(prepared, include_holdout=True)`.

## Existing modules (built, smoke-tested)

| Module | Key API |
|---|---|
| `config.py` | `load_config(path=None, overrides=None) -> Config`; `cfg.paths.*`, `cfg.database_url`, `cfg.mlflow_uri`, `cfg.stores`, `cfg.horizon`, `cfg["section"]` |
| `data/dataset.py` | `Dataset(meta, sales[N,last_day], prices[N,cal_days], calendar)`; `.truncate(day)`, `.subset(mask)`, `.date_of(d)`, `.day_of(date)`. Day `d` is 1-based, column `d-1`. |
| `data/synthetic.py` | `generate(out_dir, n_days, items_per_dept, stores, seed)` writes M5-format csvs |
| `data/store.py` | `prepare(cfg) -> state`, `load_dataset(cfg, include_holdout=False)`, `load_state/save_state`, `load_static(cfg) -> (meta, calendar, prices)`, `append_day(cfg, feed_df)` |
| `data/validate.py` | `validate_day(feed, expected_day, meta, calendar, price_matrix) -> ValidationResult(ok, errors, warnings)` |
| `data/feed.py` | `release_next_day(cfg) -> int|None`, `ingest_inbox(cfg) -> list[IngestOutcome(file, d, ok, errors, warnings)]` |
| `storage.py` | `mirror(cfg, path, key)` S3 upload when `S3_BUCKET` set |
| `features/build.py` | `FeatureSpec`, `build_features(ds, days, spec, codes, ev_codes) -> DataFrame[row, d, y, features...]`, `training_rows(ds, cutoff, spec, window, ...)`, `first_sale_day(sales)` |
| `models/lgbm.py` | `ForecastModel.from_config(cfg).fit(ds, cutoff)`; `.forecast(ds, origin, horizon=28) -> DataFrame[row, d, y, point, q10, q50, q90]`; `ForecastModel.to_matrix(pred, col, n_series) -> [N, H]`; `.save(dir)`, `ForecastModel.load(dir)`; `.cutoff_day` |
| `models/baselines.py` | `seasonal_naive(sales, H)`, `moving_average(sales, H, 28)`, `seasonal_naive_interval(sales, H) -> (lo, point, hi)` |
| `models/tracking.py` | `with start_run(cfg, name) as run: run.log_params/log_metrics/set_tags/log_artifacts`; `run.run_id` (None without MLflow); `git_commit()` |
| `models/registry.py` | `Registry(cfg)`: `.register(model, cutoff_date, metrics, mlflow_run_id, git_commit, note) -> "v0001"`, `.set_live(v)`, `.live_version()`, `.load(v=None) -> (model, info)`, `.versions()`, `.get(v)` |
| `evaluation/metrics.py` | `WRMSSE(meta, train_sales, train_prices).score(y_true[N,H], y_pred[N,H]) -> (total, per_level)`, `wape(y, yhat)`, `coverage(y, lo, hi)`, `LEVELS` |
| `db.py` | SQLAlchemy Core tables (single source of truth), `get_engine(url)`, `init_db(engine)`, `has_schema`, `replace_rows(engine, table, df, where)` |

## Modules to build

### Modelling layer — `evaluation/backtest.py`, `evaluation/error_analysis.py`

```python
@dataclass
class WindowResult:
    origin: int
    metrics: dict      # {"lgbm": {...}, "snaive": {...}, "ma28": {...}}
                       # each: wrmsse, wape, coverage (None for ma28), per_level (dict)
    predictions: pd.DataFrame  # row, d, y, point, q10, q50, q90, snaive, snaive_lo, snaive_hi, ma28

def evaluate_window(model: ForecastModel | None, ds: Dataset, origin: int, horizon: int = 28) -> WindowResult
    # ds must contain actuals for origin+1..origin+horizon. model already fitted with cutoff <= origin
    # (None -> baselines only). WRMSSE scale/weights from ds.truncate(origin).

def run_backtest(cfg, ds: Dataset, end_day: int | None = None, folds: int | None = None) -> dict
    # rolling-origin: origins end_day - k*28 for k = folds..1; refits ForecastModel.from_config(cfg) per fold.
    # writes cfg.paths.reports/backtest.json and backtest_predictions.parquet (+ fold column);
    # logs to MLflow; returns {"folds": [...], "mean": {"lgbm_wrmsse", "snaive_wrmsse", "ma28_wrmsse",
    #   "improvement_pct", "lgbm_wape", "snaive_wape", "lgbm_coverage", "snaive_coverage"},
    #   "n_series", "train_seconds"}

def run_error_analysis(cfg, ds: Dataset, predictions_path=None) -> Path  # reports/error_analysis.md + .csv
```

### Decision layer — `decision/reorder.py`, `decision/inventory.py`, `decision/simulate.py`

```python
def reorder_quantity(q90: np.ndarray, on_hand, on_order, lead_time: int, review: int) -> np.ndarray
    # q90 [N, >= L+R]; max(0, ceil(sum q90[:, :L+R] - on_hand - on_order))
def stockout_flag(q90, on_hand, lead_time) -> np.ndarray[bool]   # on_hand < sum q90[:, :L]

class Inventory:            # shared by the simulation and the live pipeline
    on_hand: np.ndarray     # [N] float
    pending: list[tuple[int, np.ndarray]]  # (arrival_day, qty)
    @classmethod initial(cls, sales: np.ndarray, days_of_cover: float) -> Inventory  # ceil(cover * mean last 28d)
    on_order -> np.ndarray
    receive(day: int) -> np.ndarray          # adds arrivals for `day`, returns qty received
    consume(demand: np.ndarray) -> DayStats  # DayStats(demand, met, lost, stockout[N] bool, on_hand_end)
    place(day: int, qty: np.ndarray, lead_time: int)  # arrives at start of day + lead_time
    to_dict() / from_dict(d)                  # JSON-serialisable, for the pipeline's state file

def simulate(cfg, ds_full: Dataset, start_day: int, n_days: int, model: ForecastModel | None = None) -> dict
    # replays days start_day+1..start_day+n_days twice (LightGBM q90 vs seasonal-naive-interval q90),
    # same rule; review on (t - start_day) % R == 0 incl. start_day. Writes reports/simulation.json,
    # reports/simulation_daily.csv. Returns {"assumptions": {...}, "lgbm": {...}, "baseline": {...},
    #   "stockout_reduction_pct", "inventory_change_pct"}; each run: stockout_days, service_level,
    #   avg_inventory_units, avg_inventory_per_item, units_ordered, lost_units
```

### Pipeline + MLOps layer — `pipeline/*.py`, `monitoring/*.py`, `cli.py`

```python
pipeline/bootstrap.py: bootstrap(cfg) -> dict
    # init_db; load items + item actuals (last db_history_days) + store_actuals; train initial model on
    # history, backtest it on the last 28 history days (evaluate_window), register + set_live, write
    # model_versions; Inventory.initial at history_end -> state file artifacts/inventory.json;
    # first forecast + recommendations.
pipeline/daily.py: run_daily(cfg) -> dict
    # ingest_inbox -> data_quality rows; for each newly ingested day (in order): actuals/store_actuals,
    # daily_error vs previous run's horizon-1 forecast, monitoring (wape_7d/28d, coverage_28d), drift,
    # inventory receive+consume with that day's sales, retrain if due (every mlops.retrain_every_days),
    # forecast from that day (forecasts table, keep last 8 runs), recommendations (+ place orders on
    # review days); prune old rows; pipeline_runs row.
    # tick(cfg) = release_next_day + run_daily
pipeline/retrain.py: retrain(cfg, force=False) -> dict
    # candidate trained to T-28, live artifact and candidate both scored on T-27..T with evaluate_window;
    # promote iff cand_wrmsse <= live_wrmsse * (1 - min_improvement) and coverage_low <= cand_cov <= coverage_high;
    # on promotion refit candidate config on all data to T, register, set_live. Always log to promotions table.
monitoring/drift.py: psi(reference, current, bins) ; drift_report(ds, ref_window, cur_window, thresholds) -> list[{feature, psi, status}]
cli.py: `python -m retail_forecast.cli <cmd>` (and `rf <cmd>`): download, synth, prepare, backtest,
    error-analysis, simulate, bootstrap, release-day, daily, tick, retrain [--force], serve, init-db
    (+ `src/retail_forecast/__main__.py` delegating to cli.main)
```

### API layer — `api/main.py` (+ helpers)

FastAPI app `retail_forecast.api.main:app`, reads only from the DB tables in
`db.py` (plus `config.yaml` thresholds and lead/review days). Responses exactly
as below; all dates ISO `YYYY-MM-DD`; fractions not percents; "latest run" =
max `run_date` for the store.

- `GET /stores` → `[{store_id, state_id, n_items}]`
- `GET /items?store=` → `{store_id, run_date, items: [{item_id, dept_id, cat_id, on_hand, forecast_28d, stockout_flag}]}` (forecast_28d = sum q50 of latest run)
- `GET /forecast?store=&item=` → `{store_id, item_id, run_date, model_version, history: [{date, sales}] (last 90d), forecast: [{date, q10, q50, q90, point}], recommendation: {on_hand, on_order, demand_q90, order_qty, stockout_flag} | null}`; 404 `{detail}` unknown item/store
- `GET /recommendations?store=` → `{store_id, run_date, lead_time_days, review_days, items: [{item_id, dept_id, cat_id, on_hand, on_order, demand_q90, order_qty, stockout_flag}]}`
- `GET /overview?store=` → `{store_id, run_date, n_items, n_at_risk, series: [{date, actual, q10, q50, q90}]}` (last 90d actuals + latest-run store sums)
- `GET /metrics` → `{model_version, trained_at, backtest: {wrmsse, baseline_wrmsse, wape, baseline_wape, coverage} | null, live: {wape_7d, wape_28d, coverage_28d}, history: [{date, wape_7d, wape_28d, coverage_28d}], drift: [{date, feature, psi, status}] (latest per feature), alerts: [{level: "warning"|"critical", message}], promotions: [{created_at, candidate_version, live_version, promoted, reason}]}`
- `GET /health` → `{status: "ok"|"degraded", db: bool, model_version}`
- 422 when `store` missing; 404 unknown store. CORS open for GET.

### Infra layer

`docker-compose.yml` (postgres, mlflow, api, scheduler, dashboard), scheduler
container (supercronic) running `tick`, `.github/workflows/`, `Makefile`,
`scripts/loadtest.py`, `deploy/` for EC2. Dashboard already built in `dashboard/`
(nginx proxies `/api/` → `api:8000`).

## v2: advanced ML layer — `src/retail_forecast/ml/` (spec v2, see bottom of SPEC.md)

New deps in image: scikit-learn 1.9.1, optuna 5.1.0. New config section `ml:` in
`config.yaml`. New DB columns: `items.segment`, `recommendations.stockout_prob`,
`recommendations.segment`, `model_versions.risk_pr_auc / risk_baseline_pr_auc /
risk_recall_top50 / tuned`; new table `anomalies`.

```python
# ml/segmentation.py — K-means demand segments
def window_stats(sales: np.ndarray, end_day: int | np.ndarray, window: int) -> dict[str, np.ndarray]
    # mean, zero_share, cv over days end_day-window+1 .. end_day (1-based, inclusive). Vectorised; NaN if window incomplete.
class Segmenter:   # StandardScaler + KMeans(n_clusters, random_state=seed) on [log1p(mean), zero_share, cv]
    window: int; labels: list[str]   # human names ordered by centroid mean demand, e.g. "fast_steady", "slow_intermittent"
    fit(sales: ndarray[N, T]) -> Segmenter        # stats at the last column
    assign(mean, zero_share, cv) -> ndarray[float] # codes, NaN where any input NaN; any shape
    label_series(sales) -> ndarray[str]            # segment name per series at the last column
    to_dict()/from_dict()                           # JSON
def per_segment_experiment(cfg, ds) -> dict         # backtest: global model vs one model per segment; reports/segmentation.{json,md}

# ml/anomaly.py — Isolation Forest on each day's load
class AnomalyDetector:
    fit(ds: Dataset, end_day: int) -> AnomalyDetector   # item-day features over ml.anomaly.history_days before end_day
    score_day(ds: Dataset, d: int) -> pd.DataFrame       # row, score, is_anomaly, sales, expected (ds includes day d)
    score_store_days(ds, d) -> pd.DataFrame              # store_id, score, is_anomaly, sales, expected
    to_dict()/from_dict() or save(path)/load(path)
def load_exclusions(cfg) -> pd.DataFrame   # columns id, d of item-days excluded from training (processed/anomalies.parquet)
def record_exclusions(cfg, flags: pd.DataFrame) -> None

# ml/stockout.py — stockout-risk classifier
FEATURES = [...]  # q10_7, q50_7, q90_7 (sums over next 7 days), on_hand, on_order, days_cover, trend_7_28,
                  # price_change, event_next_7, segment, rule_flag, ...
def build_panel(cfg, ds_full: Dataset, start_day: int, end_day: int, model: ForecastModel,
                segmenter: Segmenter | None = None, stride: int = 1) -> pd.DataFrame
    # replays decision.Inventory + reorder rule from start_day with model forecasts; one row per (series, day t)
    # with features known at end of day t and label = stock hits zero (or demand unmet) in t+1..t+7.
    # Requires model.cutoff_day <= start_day (no in-sample forecasts) else ValueError.
def risk_features(cfg, ds: Dataset, day: int, inventory: Inventory, forecast: pd.DataFrame,
                  segmenter: Segmenter | None) -> pd.DataFrame   # same FEATURES for "today", used by the live pipeline
class StockoutClassifier:   # LightGBM binary, class weights; .baseline = LogisticRegression(class_weight="balanced")
    fit(panel) / predict_proba(features_df) -> ndarray / save(path) / load(path)
def evaluate(cfg, panel: pd.DataFrame, folds: int = 3) -> dict
    # time-based folds on day; for lgbm, logreg and the reorder-rule flag: precision, recall, pr_auc,
    # recall_top50 (per store per day, averaged). Writes reports/stockout.json
def train_and_evaluate(cfg, ds_full, end_day, model=None, segmenter=None) -> tuple[StockoutClassifier, dict]

# ml/tuning.py — Optuna inside the rolling backtest
def tune(cfg, ds: Dataset, end_day: int | None = None, n_trials: int | None = None) -> dict
    # TPE sampler seeded; objective = mean WRMSSE of the point model over backtest folds;
    # reports/tuning.json {best_params, default_wrmsse, tuned_wrmsse, gain_pct, n_trials}; MLflow logged.
def load_tuned_params(cfg) -> dict | None   # used by ForecastModel.from_config when ml.tuning.enabled
```

Integration hooks (done by the ml agent once the coordinator says the owning agents have finished):
* `features/build.py`: optional `segmenter` → feature `segment` = `segmenter.assign(window_stats(...))` over the
  window ending at `d - min_lag` (leakage-safe). `training_rows(..., exclude=None)` drops (id, d) pairs.
* `models/lgbm.py`: `ForecastModel` holds/fits/saves the segmenter; `fit(ds, cutoff, exclude=None)`;
  `from_config` merges tuned params when `ml.tuning.enabled`.
* pipeline: anomaly scoring after each ingest → `anomalies` table + exclusions; segment labels → `items.segment`;
  classifier trained in bootstrap/retrain (metrics → `model_versions.risk_*`); daily `stockout_prob` → `recommendations`.
* CLI: `segment`, `anomalies --day`, `stockout`, `tune`.
* API/dashboard: see v2 API additions below.

### v2 API additions
- `/items` items: `+ stockout_prob: number|null, segment: string|null, trend_8w: number[]` (weekly unit sales, last 8 complete 7-day weeks ending at the store's latest `actuals.date`, oldest first; `[]` when the store has no actuals; 0 for weeks without rows)
- `/forecast`: `+ segment`; `recommendation.stockout_prob`
- `/recommendations` items: `+ stockout_prob, segment`; sorted by `stockout_prob` desc (nulls last), then `order_qty` desc
- `/overview`: `+ n_high_risk` (stockout_prob >= 0.5)
- `/metrics`: `+ anomalies: [{date, store_id, item_id|null, kind, score, sales, expected}]` (last 30 days, newest first, max 100),
  `+ risk: {pr_auc, baseline_pr_auc, recall_top50} | null` (live `model_versions` row)

## Static snapshot (public site) — `snapshot.py`, `.github/workflows/snapshot.yml`, `deploy/aws-snapshot/`

`python -m retail_forecast export-snapshot --out DIR [--stores CA_1 TX_1 | CA_1,TX_1] [--git-commit SHA]`
(`snapshot.export_snapshot(cfg, out_dir, stores=None, git_commit=None) -> {out, stores: {id: n_forecasts}, files, mb, seconds, snapshot}`).
It calls the real FastAPI app in-process (`TestClient`, `get_engine_dep` → `cfg.database_url`, `get_config` → `cfg`,
TTL cache cleared), so every file is byte-for-byte the live response; any non-200 aborts. The tree is written to a
temp sibling directory and swapped in (a failed export keeps the previous one). Holds the pipeline lock.

Layout under `DIR` (= `<site>/data/`):

| File | Content |
|---|---|
| `snapshot.json` | `{mode: "snapshot", generated_at: "YYYY-MM-DDTHH:MM:SSZ" (UTC), data_as_of: "YYYY-MM-DD" (max store_actuals.date of the exported stores) \| null, model_version, stores: [ids], git_commit}` |
| `health.json`, `stores.json`, `metrics.json` | `GET /health`, `/stores`, `/metrics` |
| `stores/{store}/items.json`, `overview.json`, `recommendations.json` | `GET /items?store=`, `/overview?store=`, `/recommendations?store=` |
| `stores/{store}/forecast/{item_id}.json` | `GET /forecast?store=&item=`, one per item of `items.json` (3,049 for CA_1) |

File names are `encodeURIComponent(id)`; ids that encoding would change (anything outside `[A-Za-z0-9_.~-]`) are
rejected, because a percent-encoded S3 key is not matched by the decoded request path. Size for CA_1: 3,056 files,
≈ 17 MB, ≈ 50 s (SQLite on local disk).

Workflow `snapshot.yml` (daily 03:17 UTC + `workflow_dispatch` inputs `ticks` (default 1), `force_bootstrap`;
`concurrency: snapshot`; runs only if `vars.SNAPSHOT_ENABLED == 'true'` on `main`): build image `base` → OIDC role
`vars.AWS_ROLE_ARN` → `scripts/snapshot_state.sh pull` (`s3://$SNAPSHOT_BUCKET/state/data/` ↔ `RF_DATA_DIR=data/live`,
excluding `m5/`) → if no `data/live/.bootstrapped` or forced: raw csvs from `state/m5/` (else Kaggle secrets, else
`SNAPSHOT_DEMO=true` synth), `prepare`, `bootstrap`, push state → `tick --days N` (OMP_NUM_THREADS=4) →
`export-snapshot --out build/data` → dashboard `npm ci && npm run build` with `VITE_DATA_MODE=static` (other VITE_* at
defaults), `build/data` copied to `dist/data` → S3 `site/`: `assets/*` `max-age=31536000, immutable`, `data/*`
`max-age=300` (`--delete`), other root files `max-age=0, s-maxage=300` → CloudFront invalidation `/`, `/index.html`,
`/data/*` → prune old `assets/` → push state (`if: always()` when the tick succeeded) → artifact `reports/` + `run.log`.
Variables: `AWS_ROLE_ARN`, `AWS_REGION`, `SNAPSHOT_BUCKET`, `CLOUDFRONT_DISTRIBUTION_ID`, `SNAPSHOT_ENABLED`, optional
`SNAPSHOT_STORES` (default CA_1), `SNAPSHOT_DEMO`; optional secrets `KAGGLE_USERNAME`/`KAGGLE_KEY`.

Bucket layout: `site/` (CloudFront origin path `/site`, OAC, the only prefix CloudFront may read), `state/m5/` (raw M5
csvs, uploaded once), `state/data/` (pipeline state). Stack `deploy/aws-snapshot/stack.yml`: CloudFront maps 403/404
→ `/index.html` (200); optional `CustomDomainName` + `AcmCertificateArn` (us-east-1) add the alias and certificate.

## File ownership

| Layer agent | Owns (may create/edit) |
|---|---|
| data | `src/retail_forecast/data/**`, `storage.py`, `tests/conftest.py`, `tests/test_data_*.py` |
| modelling | `features/**`, `models/**`, `evaluation/**`, `tests/test_features*.py`, `tests/test_model*.py`, `tests/test_metrics*.py`, `tests/test_backtest*.py` |
| decision | `decision/**`, `tests/test_decision*.py`, `tests/test_simulat*.py` |
| pipeline | `pipeline/**`, `monitoring/**`, `cli.py`, `__main__.py`, `tests/test_pipeline*.py`, `tests/test_monitoring*.py`, `tests/test_cli*.py` |
| api | `api/**`, `tests/test_api*.py` |
| infra | `docker-compose*.yml`, `Dockerfile*` (root), `docker/**`, `.github/**`, `Makefile`, `scripts/**` (not `dev.sh`), `deploy/**` |
| ml (v2) | `src/retail_forecast/ml/**`, `tests/test_ml_*.py`; later the integration hooks above |
| integration | everything, after the layer agents finish; `README.md`, `docs/**` |

`db.py`, `config.py`, `config/config.yaml`: read-only for layer agents — add
a change request to the log below instead.

## Change log

(Layer agents append: `- [layer] what changed / what you need from whom`.)
- [decision] `simulate(cfg, ds_full, start_day=None, n_days=None, model=None)`: both args optional (defaults `n_days = data.holdout_days`, `start_day = ds_full.last_day - n_days`); CLI `simulate` should pass `start_day=state["history_end"]`. Extra helper `decision.simulate.run_policy(actual, start_day, n_days, inventory, q90_at, L, R)` replays one forecast source. Result has extra keys `period`, `model` (`cutoff_day`, `retrains`), `service_level_change`, `seconds`, and per-run `demand_units`, `met_units`, `first_order_units`. `*_pct` values are percents (e.g. 35.2), `stockout_reduction_pct` positive = fewer stockouts with LightGBM; `None` when baseline has 0 stockout days. Raises ValueError if `model.cutoff_day > start_day` (leakage). `reorder_quantity` returns int64; `Inventory.receive(day)` receives everything with arrival_day <= day (robust to skipped days).
- [decision] `scripts/dev.sh` does not forward `RF_RAW_DIR` into the container although the "Running code" example above uses it; workaround `scripts/dev.sh sh -c 'RF_RAW_DIR=... python ...'`. Request (integration): add `-e RF_RAW_DIR` (and `MLFLOW_TRACKING_URI`) passthrough.
- [api] `api/main.py` + `api/schemas.py` built; tests `tests/test_api.py`. Clarifications (no changes needed from other layers):
  `/metrics.live` is `null` when `monitoring` is empty (dashboard type already allows it); `backtest`/`model_version`/`trained_at`
  come only from the `is_live` row of `model_versions`. Stale-forecast alert compares max `forecasts.run_date` with max
  `store_actuals.date`: gap >= 1 day → warning, >= `decision.lead_time_days` → critical; actuals but no forecasts → critical.
  Drift alerts use `mlops.monitoring.psi_*` on the latest PSI per feature (not the stored `status`). `/items` and `/forecast`
  take the latest `forecasts` run and the latest `recommendations` run per store separately (normally the same date);
  items without a recommendation get `on_hand=0, stockout_flag=false`, without forecasts `forecast_28d=0`. `/overview.n_items`
  = rows in `items` for the store. History windows are the 90 days ending at the series' latest actual. DB unreachable or
  missing tables → 503 `{detail}` on data endpoints; `/health` stays 200 with `status: "degraded"`.
  Responses of /stores, /items, /recommendations, /overview, /metrics are cached in-process for 30 s (keyed by run_date), so
  the pipeline's writes show up within 30 s. Pipeline: please keep writing `store_actuals` for every ingested day (the
  stale-forecast alert and /overview depend on it) and set `items.state_id`.
- [pipeline] Done: `pipeline/{common,bootstrap,daily,retrain}.py`, `monitoring/{drift,live}.py`, `cli.py`, `__main__.py`.
  `store_actuals` is written for every store on every processed day (bootstrap: full history), `items.state_id` is set,
  and forecasts + recommendations of a run share one `run_date` (written in the same step). State additions in
  `state.json` (data agent FYI, `prepare` resets them): `last_processed` (last day fully processed by the live
  pipeline; `run_daily` processes `last_processed+1 .. last_ingested` in order), `bootstrapped_day`; existing
  `last_retrain_day`, `inventory_start_day` are now filled. Inventory state is `artifacts/inventory.json`
  (`{"day", "inventory": Inventory.to_dict()}`). Each registered version also gets
  `registry/vNNNN/backtest_model/` (same config fitted at cut-off - 28; used as the live side in promotion
  comparisons so the live model is never scored in-sample - see `pipeline/retrain.py` docstring). Retrain signature
  extended with keyword-only extras: `retrain(cfg, force=False, *, ds=None, day=None, record_run=True)`.
  `daily_error.abs_error` uses the `point` forecast (same as backtest WAPE); `monitoring` rows are pooled across stores.
  Promotions for non-promoted candidates use `candidate_version = "cand-d<T>"` (not registered).
  `pipeline_runs.status` in {ok, warning (some feed file rejected), noop (nothing new), failed}; `message` starts with
  the job name (`daily:`, `retrain:`, `bootstrap:`).
- [pipeline → infra] `scripts/dev.sh` does not forward `DATABASE_URL`/`MLFLOW_TRACKING_URI`; without them the pipeline
  uses SQLite at `$RF_DATA_DIR/forecast.db` (fine for dev). The scheduler container should run
  `python -m retail_forecast tick` daily; retraining is triggered inside `tick` when due (no separate cron needed,
  `retrain --force` exists for manual runs).
- [data] Done: reviewed/optimised `data/{dataset,store,validate,feed,synthetic}.py`, added `data/download.py`, tests
  `tests/test_data_{store,validate,feed,download}.py` (replace `test_smoke.py`). Public signatures unchanged. Notes:
  * `data/download.py: download_m5(cfg, force=False) -> Path` (alias `download`, which `cli.py download` already
    tries first). Raises `KaggleCredentialsError` (no/invalid credentials), `KaggleRulesError` (HTTP 403, rules not
    accepted), `DownloadError` (other) - all `RuntimeError` subclasses with user-facing messages; files already
    present are skipped. Pipeline: the CLI fallback that calls `KaggleApi` directly can go.
  * `load_static(cfg)` prices: `store_id`/`item_id` are now categoricals, `wm_yr_wk` int32, `sell_price` float32
    (6.8M rows for all stores). Long sales parquet files store `id` as a dictionary/categorical column.
  * `prepare` now fails fast (before wiping anything) on: non-contiguous day columns / calendar, duplicate ids,
    NaN or negative sales, `holdout_days` outside `[0, last_day)`, calendar shorter than the sales.
    It rewrites `state.json` with only its base keys (pipeline keys such as `last_processed` are dropped).
  * `load_dataset` raises if a whole day is missing (gap), otherwise fills single missing series-days with 0 and
    logs a warning. `Dataset.truncate(d < 1)` raises ValueError, `Dataset.date_of(d)` raises IndexError outside
    the calendar (previously `d=0` silently returned the last date).
  * `validate_day` additionally rejects: empty file, non-integer `d`, missing ids, bool sales; warns on fractional
    sales. A rejected day blocks the following days ("missing date(s) before it") until a corrected file for it
    is dropped into the inbox - by design, so no day is ever skipped silently.
  * Rejected feed files are mirrored to S3 under `rejected/` (raw ones under `raw/` as before).
- [data → infra/integration] Same as above: `scripts/dev.sh` does not forward `RF_RAW_DIR`, so
  `RF_RAW_DIR=... scripts/dev.sh ...` silently uses the shared `data/m5` (`scripts/dev.sh env RF_RAW_DIR=... cmd`
  works). Please add `-e RF_RAW_DIR`.
- [infra] Stack: `docker-compose.yml` (postgres 16.16-alpine3.24, mlflow v3.18.0, api, scheduler, dashboard), root
  `Dockerfile` targets `base` / `app` / `scheduler` (supercronic v0.2.51), `docker/` (entrypoints, crontab, tick.sh),
  `.github/workflows/{ci,deploy}.yml`, `Makefile`, `scripts/loadtest.py`, `deploy/`, `.env.example`.
  Runtime contract the containers rely on (pipeline/api/data agents please keep):
  * scheduler first start runs, with only env vars (`RF_DATA_DIR=/app/data`, `RF_RAW_DIR=/app/data/m5`, `RF_STORES`,
    `DATABASE_URL`, `MLFLOW_TRACKING_URI`): `cli synth --days N --items-per-dept K --seed 42 [--stores=CA_1]`
    (RF_DEMO=1 only) or `cli download` (Kaggle creds), then `cli prepare`, `cli bootstrap`; after that supercronic
    runs `cli tick` every `TICK_SCHEDULE` (default `*/10 * * * *`). `tick` must retrain itself every 7 days.
    Any non-zero exit in prepare/bootstrap restarts the container and retries (so they must be re-runnable).
  * api container runs `cli init-db` (must be idempotent and safe to run while the scheduler bootstraps) and then
    `uvicorn retail_forecast.api.main:app --workers $API_WORKERS`; healthcheck = HTTP 200 from `/health`.
  * reports written to `cfg.paths.reports` (`/app/data/reports`) appear on the host in `./data/reports`
    (`REPORTS_HOST_DIR`). Real M5 csvs are imported from host `./data/m5` (`M5_HOST_DIR`).
  * `scripts/loadtest.py` uses `GET /stores` → `[{store_id}]`, `GET /items?store=` → `{items: [{item_id}]}`,
    `GET /forecast?store=&item=`.
- [infra → integration] `scripts/dev.sh` is not infra-owned (per the task brief), so the data agent's request
  above (`-e RF_RAW_DIR`) is for integration. It matters: agents running without it write into the shared
  `data/m5`, which the compose stack imports as "real M5" data on first bootstrap.
- [infra → dashboard/integration] `dashboard/nginx.conf` uses a static `proxy_pass http://api:8000/`: nginx resolves
  `api` once at start-up and exits if it cannot. Compose mitigates this (`depends_on: api` with `restart: true`), but
  a more robust config is `resolver 127.0.0.11 valid=10s ipv6=off; set $api http://api:8000;` and
  `rewrite ^/api/(.*)$ /$1 break; proxy_pass $api;` inside `location /api/`.
- [infra → api] `/health` returns `{"status": "ok", "model_version": null}` before the first bootstrap; consider
  "degraded" when no live model / no forecasts exist (the deploy workflow and compose healthcheck only need HTTP 200).
- [infra → integration] MLflow 3.x server starts a GenAI job runner (~1.6 GB RAM); compose disables it with
  `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`. MLflow only accepts Host headers listed in `--allowed-hosts`
  (`mlflow:5000`, `localhost:5000`, ...); add yours if you expose it differently.
- [infra → modelling/all agents] **LightGBM `num_threads: 0` + a busy host = 100x slowdown.** On this 12-core dev host
  (load average ~60 from parallel agents) a 26k-row quantile model took > 180 s per 100 rounds with all threads vs
  1.8 s with `num_threads` 1-2 (OpenMP spin-waiting). api and scheduler get `OMP_NUM_THREADS` from `.env`
  (empty default = vCPUs - 1, computed by the image entrypoint `docker/env.sh`), which `num_threads: 0` honours.
  (Update: coordinator reports dev.sh now forwards RF_RAW_DIR/DATABASE_URL/MLFLOW_TRACKING_URI; the dev.sh
  requests above are resolved.)
- [api] v2 API additions implemented (`api/main.py`, `api/schemas.py`, `tests/test_api.py`). Decisions: `segment` =
  `items.segment`, falling back to the latest `recommendations.segment` (/recommendations prefers the recommendation row's
  value); `n_high_risk` counts `stockout_prob >= 0.5` in the latest recommendations run (null if there is no run).
  `/metrics.anomalies` window = the 30 days ending at max `store_actuals.date` (or max `anomalies.date` when there are no
  actuals), ordered by date desc then score desc; a null `kind` is reported as "item"/"store_day" based on `item_id`.
  `/metrics.risk` is null when there is no live model or all three risk columns are null.
- [decision] RF_RAW_DIR / MLFLOW_TRACKING_URI passthrough request above is resolved by the updated `scripts/dev.sh`.
- [ml] Phase 1 done: `ml/{segmentation,anomaly,stockout,tuning,_common}.py`, tests `tests/test_ml_{segmentation,anomaly,stockout,tuning}.py`.
  Contract signatures kept; additions (all optional / keyword-only):
  * `segmentation`: `window_stats(sales, end_day, window)` takes an int (-> `[N]`) or 1-D day array (-> `[N, D]`).
    `Segmenter.from_config(cfg)`, `.codes_at(sales, end_day=None)` (codes from the window ending at `end_day`),
    `.name_of(codes)` ("unknown" for NaN), `.profile()`; `segment_frame(ds, seg) -> id, store_id, item_id, segment`
    (for `items.segment`). `per_segment_experiment(cfg, ds, end_day=None, folds=None, num_boost_round=None,
    min_train_rows=None)` (point model only; segments with too few rows fall back to global).
  * `anomaly`: `AnomalyDetector.from_config(cfg)`, persistence is `save(path)/load(path)` (joblib).
    `score_day`/`score_store_days` raise ValueError for `d <= fitted end_day`. `score_day` also returns
    `d, id, store_id, item_id`; `score_store_days` returns `store_id, d, score, is_anomaly, sales, expected`.
    `exclusions_from_flags(ds, items_df, stores_df) -> id, d, kind, score` (a flagged store-day excludes all
    its item-days). Optional config keys `ml.anomaly.{n_estimators, min_abs_dev (3), min_ratio (2),
    store_threshold (5)}`.
  * `stockout`: `risk_features(..., *, review_anchor=None)` (pass `state["inventory_start_day"]`; else
    `days_to_review` is NaN). Inventory passed to it must be the state at the end of the day *after* any order
    placed that day. `train_and_evaluate(..., *, panel_days=None, stride=None, folds=None, save=True)` saves to
    `artifacts/stockout/` (`StockoutClassifier.load` restores `.segmenter` too). `evaluate(..., *, test_days=None,
    write=True)`. `StockoutClassifier.baseline_proba(df)`, `.threshold`, `.baseline_threshold`;
    `risk_summary(result) -> {pr_auc, baseline_pr_auc, recall_top50}` for `model_versions.risk_*`.
    Optional config keys `ml.stockout.{num_boost_round (300), params, threshold_days (28)}`.
  * `tuning`: `tune(..., *, folds=None, num_boost_round=None, timeout=None, write=True)`; `load_tuned_params(cfg)`
    returns `{"params": {num_leaves, min_data_in_leaf, learning_rate, feature_fraction, lambda_l2},
    "num_boost_round", "tweedie_variance_power"}` - `from_config` should merge `params` into `model.params` and
    override the other two.
  No db.py / config.yaml / conftest.py changes needed. Phase 2 (hooks) waits for the coordinator.
- [modelling → integration/config owner] Modelling layer done. Public signatures unchanged; additions:
  * **Config change request (`config/config.yaml`, `model:` section):**
    `num_boost_round: 300` (was 600), `params.learning_rate: 0.1` (was 0.05), and a new block
    `calibration: {method: holdout, target: 0.8, window: 28}`. Code reads all three with these defaults
    (calibration defaults to `holdout` when the key is missing). Reason: same accuracy at half the cost
    (200-series 3-fold backtest: WRMSSE 0.618 vs 0.623, WAPE 0.396 vs 0.395), and one-store fit time.
    Timing (2 threads, 600 series x 730-day window measured, linear extrapolation to 3,050 series):
    300 rounds + holdout calibration ~6 min per fit (7 boosters), ~3.5 min without calibration;
    current 600/0.05 defaults would be ~12 min with calibration.
  * `model.calibration.method`: `none` | `holdout` | `insample`. `holdout` trains 3 extra quantile boosters to
    `cutoff-28` and fits one scale factor per tail of the q10/q90 range (around q50) on the 28 days before the
    cut-off; the scales are stored in `model.json` (`interval_scale`, `calibration_info`). So **one fit = 7
    boosters** with holdout (4 with `none`); pipeline: do not add another refit for calibration. Models saved
    before this change load with no calibration.
  * `ForecastModel.forecast(..., calibrated=True)` / `predict_days(..., calibrated=True)`: new optional kwarg
    (False = raw quantile range). Output columns unchanged.
  * Forecasts are 0 for series-days with no sell price (not on sale) - all of point/q10/q50/q90.
  * `WRMSSE.score` now raises on shape mismatch or NaN; weights of series with undefined scale are dropped and the
    level's weights renormalised to 1. Scale computation vectorised (same values).
  * `evaluate_window` metrics for `lgbm` also carry `wape_q50`, `coverage_raw` (uncalibrated), `below_q10`,
    `above_q90`. `backtest_predictions.parquet` has `fold` and `origin` columns. `run_backtest` result also has
    `horizon`, `end_day`, `lgbm_beats_snaive_all_folds`, `git_commit`, `mlflow_run_id`, per-fold `calibration`,
    and `mean.lgbm_coverage_raw`, `mean.ma28_wape`. `run_error_analysis` runs the backtest first if no predictions
    file exists; writes `reports/error_analysis.{md,csv}`.
  * New module `models/calibration.py` (`fit_interval_scale`, `apply_interval_scale`).
  * Incident: my early probe runs used `scripts/dev.sh` without forwarding `RF_RAW_DIR`, so `synthetic.generate`
    overwrote the shared host `data/m5` csvs (it now holds a 3,050-series x 1,941-day synthetic CA_1 set, ~36 MB).
    The compose stack was not affected (own volume). Whoever owns `data/m5` should regenerate it
    (`scripts/dev.sh python -m retail_forecast.cli synth ...`) or delete it; I was not permitted to.
- [ml] Phase 2 (integration hooks) done; full suite green (165 tests, ~61 s).
  * `features/build.py`: `build_features(..., segmenter=None)` adds column `segment` (codes from the window ending
    at `d - min_lag`; leakage test extended); `training_rows(..., exclude=None, segmenter=None)` drops `(id, d)`
    pairs as training targets only; helper `exclusion_mask`.
  * `models/lgbm.py`: `ForecastModel` fields `segmentation` (settings or None), `segmenter`, `tuned`;
    `feature_names` property (= spec names + `segment`); `fit(ds, cutoff, exclude=None)` fits the segmenter at
    the cut-off (and a separate one at the calibration origin); saved/loaded in `model.json`. `from_config`
    enables the segment feature unless `ml.segmentation.as_feature: false` (optional key, default true) and
    merges `reports/tuning.json` when `ml.tuning.enabled`. `models/registry.py`: `Registry.update_metrics`.
    Note: on synthetic data the segment feature costs ~1% WRMSSE (600 series, 3 folds: 0.4521 vs 0.4477).
  * pipeline: new `pipeline/ml_hooks.py`. Bootstrap trains the stockout classifier (panel `T-panel_days..T`,
    extra ForecastModel at the panel start), fits the anomaly detector, writes `items.segment` and
    `model_versions.risk_*`/`tuned` (stored in each version's `metrics`). Daily: anomaly scoring after the
    actuals of each day -> `anomalies` + `processed/anomalies.parquet`; recommendations get `stockout_prob`
    (state after today's order) and `segment`; `items.segment` updated. Retrain: all fits use the exclusions;
    the classifier is refreshed from a panel chunk replayed with the candidate's backtest twin (cut-off T-28,
    no extra fit) appended to `artifacts/stockout_panel.parquet` (last `panel_days` days); the detector is refit
    at T; risk metrics go to the new version on promotion, else update the live version. `unfitted_copy`
    clears the segmenter, so every fit (candidate, twin, live refit) fits its own segmenter at its own cut-off
    with the same settings (like-for-like, no centroid leakage into the twin's window). `anomalies` is reset
    by bootstrap. Optional key `ml.stockout.pipeline_stride` (default 3). Avoid `panel_stride` = review_days
    (7): every panel day would sit at the same point of the review cycle.
  * CLI: `segment [--experiment --folds --rounds]`, `anomalies [--day D --holdout --top]`,
    `stockout [--end-day --panel-days --stride --folds --holdout]`, `tune [--trials --folds --rounds --timeout]`.
  * Tests: `tests/test_ml_integration.py`, extended `tests/test_features_leakage.py`.
- [integration] Reconciled all entries above against the code. Fixes:
  * `cli.py`: `error-analysis` imported `run_error_analysis` from `evaluation.backtest` (lives in
    `evaluation.error_analysis`) -> ImportError at run time; fixed + `test_lazy_imports_resolve` checks every
    handler import. `download` now calls `data.download.download_m5` only (dead `KaggleApi` fallback removed,
    `--force` added, `DownloadError` -> readable exit). `simulate` prints the full result (period, seconds, ...).
    stdout carries only the JSON result (MLflow's "View run" prints are redirected to stderr).
    `prepare/bootstrap/release-day/daily/tick/retrain` take an exclusive `$RF_DATA_DIR/.pipeline.lock`, so a manual
    `compose exec scheduler ... tick` waits for a running cron tick instead of racing it on state/inventory.
  * `models/tracking.py`: a run started inside another (stockout classifier inside bootstrap/retrain) is now a
    nested child run; before, MLflow raised "Run ... is already active" and the classifier run was not tracked.
  * `db.init_db`: additive migration (ALTER TABLE ADD COLUMN for missing nullable columns) - a DB created before
    the v2 columns made every v2 query fail (503). Tolerates the api/scheduler CREATE race. `get_engine`: Postgres
    pool 10 + 20 overflow (default 5 + 10 starved the 40-thread API pool under load).
  * `api/main.py`: `TTLCache` is single-flight (one recompute per key at expiry) and serves the last good value
    for up to 10 min when a recompute hits a DB error; `_require_store` no longer raises StopIteration (500) when
    `items` is rewritten mid-request. No 503 observed in ~10k polled requests across re-bootstraps and ticks.
  * `pipeline/bootstrap.py`: clears stale live-state artifacts (stockout classifier + panel, anomaly detector,
    exclusions, inventory) so a re-bootstrap on other data cannot merge the old panel; the DB tables are now
    reset *after* training, so the API serves the previous data until the new model is ready (seconds of gap
    instead of ~30 min on real data). `pipeline/ml_hooks.py` uses `ml._common.ml_cfg` (duplicate helper removed).
  * `docker/entrypoint-scheduler.sh`: `RF_FORCE_BOOTSTRAP` is applied once per value (`$RF_DATA_DIR/.force-bootstrap`),
    so `restart: unless-stopped` does not re-bootstrap on every restart. Compose: dashboard no longer restarts
    with the api (nginx resolves `api` per request).
  * `config.yaml`: documented keys the code read with defaults only: `ml.segmentation.as_feature`,
    `ml.anomaly.{n_estimators,min_abs_dev,min_ratio,store_threshold}`,
    `ml.stockout.{pipeline_stride,num_boost_round,pos_weight,threshold_days,params}`.
  * CI pytest sets `OMP_NUM_THREADS=2` like `scripts/dev.sh`. `.gitignore` adds `node_modules/`, `dist/`, `*.zip`.
- [integration, 2] `decision.simulate.frontier(cfg, ds_full, start_day=None, n_days=None, model=None,
  multipliers=None) -> dict` + CLI `simulate --frontier [--multipliers 0.8,...]`: like-for-like policy comparison.
  Each source's q90 is computed once per review day and `run_policy` is replayed with the order-up-to level
  scaled by a safety multiplier m (m = 1 always included and identical to `simulate`), tracing stockout days vs
  average inventory for LightGBM and the seasonal-naive baseline. `comparisons.at_<run>_default` gives (a) both
  policies' stockout days at that run's default inventory and (b) the inventory each needs for its stockout days
  (linear interpolation; None outside the traced range). Writes `reports/simulation_frontier.{json,csv}`.
  `config.yaml mlops.monitoring.wape_warning/critical` 0.60/0.80 -> 0.90/1.10: real CA_1 item-level daily WAPE is
  ~0.75 (backtest 0.76), so the old values alerted permanently.
- [api] `/items` adds `trend_8w: number[]` per item (dashboard sparklines): 8 weekly sums oldest first, ending at the store's
  latest `actuals.date`; one `GROUP BY item_id, week` query over `actuals` per store (date > latest - 56); `[]` if the store has
  no actuals; covered by the 30 s /items cache.
- [dashboard] Static snapshot mode for the S3 + CloudFront site. Build with `VITE_DATA_MODE=static` (defaults: `VITE_API_BASE=./data`, `VITE_BASE_PATH=/`; set `VITE_BASE_PATH=/sub/` if not served from the bucket root), `npm ci && npm run build` in `dashboard/`, then upload `dist/` with the snapshot under `dist/data/`: `stores.json`, `metrics.json`, `health.json`, `snapshot.json`, `stores/<S>/{items,overview,recommendations}.json`, `stores/<S>/forecast/<item>.json` (store/item URL-encoded; files = exact live API JSON). Relative `VITE_API_BASE` resolves against origin + `VITE_BASE_PATH`, never the current route, so deep links work. CloudFront must map 403/404 to `/index.html` (200); a missing data file returned as that HTML is treated as 404. The live Docker image is unchanged (`VITE_DATA_MODE=live`, `VITE_API_BASE=/api`).
- [snapshot] Static snapshot deployment (section "Static snapshot" above). New: `src/retail_forecast/snapshot.py`, CLI
  `export-snapshot` (in `LOCKED_COMMANDS`; `httpx` logger quietened), `tests/test_snapshot.py`, `scripts/snapshot_state.sh`,
  `.github/workflows/snapshot.yml`, `deploy/aws-snapshot/{stack.yml,README.md}`. The EC2 guide moved to
  `deploy/ec2/README.md` together with `ec2-setup.sh` and `iam-policy.json` (on tag `v1-fullstack-ec2` they are still in
  `deploy/`). Matches the `[dashboard]` static layout above: files are written under `dist/data/`, store/item names
  URL-encoded (ids needing encoding are rejected). No API, db or config changes.
- [dashboard] One-page KPI dashboard replaces the multi-page app (no API, snapshot or config changes). Route `/` only;
  analyses open in modals whose state is in the query (`?view=sku&id=`, `dept&id=`, `cat&id=`, `risk&band=`,
  `cover&band=`, `segment&id=`, `order`, `sales`, `accuracy`, `health`, `stockout`, `how`; plus `store`, `cat`). Old
  routes (`/order`, `/reorder`, `/products[/:id]`, `/reliability`, `/how-it-works`, `/health`) redirect to `/` with the
  matching modal. All aggregations are client-side from `/items` + `/recommendations`; live and static modes unchanged.
