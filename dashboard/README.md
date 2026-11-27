# Dashboard

React + TypeScript (Vite) dashboard for the retail demand forecasting service, written for store managers:
Today (what needs attention), What to order (with CSV download), Products, Forecast reliability (plain-language
checks, with technical metrics behind an "For analysts" disclosure) and How this works.
Plain-language labels live in `src/plain.ts` and `src/reliability.ts`.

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
`/products/FOODS_1_001?store=CA_1` still loads `/data/stores/CA_1/forecast/FOODS_1_001.json`.
The host must serve `index.html` for unknown paths (CloudFront custom error response 403/404 -> `/index.html`, 200).
A missing data file that comes back as that HTML is treated as "not in this snapshot" (404).
Keep `VITE_BASE_PATH` absolute: `base: "./"` breaks asset URLs on deep links with `BrowserRouter`.

## Build & deploy

```bash
npm run build      # tsc type-check + vite build -> dist/
docker build -t forecast-dashboard .
```

The Docker image serves `dist/` with nginx; `nginx.conf` falls back to `index.html` for client
routes and proxies `/api/` to `http://api:8000/` (prefix stripped). The `api` hostname is resolved per
request through Docker's embedded DNS (`127.0.0.11`), so nginx starts even before the API container is up.
