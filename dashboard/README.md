# Dashboard

React + TypeScript (Vite, Recharts) one-page KPI dashboard for the retail demand forecasting service.
Everything sits on `/`: a navy header (store, data date, "How it works", light/dark toggle), category chips
(All / Foods / Hobbies / Household) that filter the whole page, six KPI tiles and a 12-column grid of cards.
Clicking any tile, card, bar, donut slice or table row opens a deep-analysis modal.

| Card | Opens |
|---|---|
| KPI: expected sales next 4 weeks (Δ vs last 4, weekly sparkline) | `?view=sales` |
| KPI: items to order today + units | `?view=order` (full order sheet, totals, CSV, print) |
| KPI: likely to run out in 7 days (+ watch) | `?view=risk&band=likely` |
| KPI: forecast accuracy vs the simple method; range reliability gauge | `?view=accuracy` |
| KPI: median days of stock cover | `?view=cover` |
| Store sales (90 days actual + 28 days expected, likely range, today marker; weekly when a category is picked) | `?view=sales` |
| Stockout risk mix donut (Likely / Watch / OK) | `?view=risk&band=likely\|watch\|ok\|all` |
| Top 10 items most likely to run out | `?view=sku&id=FOODS_3_167` |
| Expected sales / units to order by department | `?view=dept&id=FOODS_3`, `?view=cat&id=FOODS` |
| Days-of-cover histogram (0–3, 3–7, 7–14, 14–28, 28+) | `?view=cover&band=0-3` (`none` = no sales expected) |
| Demand patterns (sales-pattern segments) | `?view=segment&id=fast_steady` |
| Forecast error over time | `?view=accuracy` |
| Model health tiles | `?view=health` (drift, unusual days, warnings), `?view=accuracy`, `?view=stockout` |
| "How it works" button | `?view=how` |

Modal state lives in the query string (with `?store=` and `?cat=`), so every analysis is deep-linkable and the back
button closes it. Old routes redirect to `/` with the matching modal: `/order` and `/reorder` → `order`,
`/products` → `risk&band=all`, `/products/:id` → `sku`, `/reliability` → `accuracy`, `/how-it-works` → `how`,
`/health` → `health`.

All aggregations (category, department, segment, risk band, cover buckets) are computed in the browser from
`/items` + `/recommendations` (`src/analytics.ts`, pure functions, memoised in the components). Long tables in modals
page 100 rows at a time; Print renders every row. Plain-language labels live in `src/plain.ts`,
`src/reliability.ts` and `src/analytics.ts`; technical terms (WRMSSE, WAPE, PSI, PR-AUC) appear only inside modals,
each with a one-line explanation.

Layout of `src/`: `Dashboard.tsx` (the page), `data.tsx` (loads and shares the store's data), `modalNav.ts`
(URL modal state), `components/` (Header, KPI tile, Card, accessible Modal, DataTable), `charts/` (Recharts sales,
weekly and trend charts; HTML bar/column charts whose bars are buttons; donut; gauge; sparkline; colour roles),
`modals/` (one file per analysis).

## Development

```bash
npm install && npm run dev
```

Opens on http://localhost:5173. Requests to `/api/*` are proxied to the API at
`http://localhost:8000` with the `/api` prefix stripped (see `vite.config.ts`).

## Configuration (build-time)

| Variable         | Default                         | Purpose |
|------------------|---------------------------------|---------|
| `VITE_DATA_MODE` | `live`                          | `live` calls the API; `static` reads a daily JSON snapshot. |
| `VITE_API_BASE`  | `/api` (live), `./data` (static) | Where requests go. Relative values resolve against the site root, not the current route. |
| `VITE_BASE_PATH` | `/`                             | Absolute path the site is served from, e.g. `/dashboard/`. Sets Vite `base` and the router basename. |

Example: `VITE_API_BASE=http://localhost:8000 npm run dev` calls the API directly (the API must allow CORS).

### Static snapshot mode

`VITE_DATA_MODE=static npm run build` produces a site that needs no API. Put the snapshot next to it
under `data/` (so `dist/data/...`); each file holds exactly the live API's JSON for that request:

| Request                          | File |
|----------------------------------|------|
| `/stores`, `/metrics`, `/health` | `stores.json`, `metrics.json`, `health.json` |
| `/items?store=S`                 | `stores/S/items.json` |
| `/overview?store=S`              | `stores/S/overview.json` |
| `/recommendations?store=S`       | `stores/S/recommendations.json` |
| `/forecast?store=S&item=I`       | `stores/S/forecast/I.json` (store and item URL-encoded) |
| (metadata)                       | `snapshot.json` = `{mode:"snapshot", generated_at, data_as_of, model_version, stores, git_commit}` |

Paths resolve as `origin + VITE_BASE_PATH + data/...`, so a deep link such as
`/?view=sku&id=FOODS_1_001&store=CA_1` still loads `/data/stores/CA_1/forecast/FOODS_1_001.json`.
The host must serve `index.html` for unknown paths (CloudFront custom error response 403/404 -> `/index.html`, 200).
A missing data file that comes back as that HTML is treated as "not in this snapshot" (404).
Keep `VITE_BASE_PATH` absolute: `base: "./"` breaks asset URLs on old deep links such as `/products/X` with `BrowserRouter`.

## Build & deploy

```bash
npm run build      # tsc type-check + vite build -> dist/
docker build -t forecast-dashboard .
```

The Docker image serves `dist/` with nginx; `nginx.conf` falls back to `index.html` for client
routes and proxies `/api/` to `http://api:8000/` (prefix stripped). The `api` hostname is resolved per
request through Docker's embedded DNS (`127.0.0.11`), so nginx starts even before the API container is up.
