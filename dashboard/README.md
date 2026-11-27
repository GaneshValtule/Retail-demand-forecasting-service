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

## Configuration

| Variable        | Default | Purpose                                                   |
|-----------------|---------|-----------------------------------------------------------|
| `VITE_API_BASE` | `/api`  | Base URL prepended to every API path (build-time setting). |

Example: `VITE_API_BASE=http://localhost:8000 npm run dev` calls the API directly (the API must allow CORS).

## Build & deploy

```bash
npm run build      # tsc type-check + vite build -> dist/
docker build -t forecast-dashboard .
```

The Docker image serves `dist/` with nginx; `nginx.conf` falls back to `index.html` for client
routes and proxies `/api/` to `http://api:8000/` (prefix stripped). The `api` hostname is resolved per
request through Docker's embedded DNS (`127.0.0.11`), so nginx starts even before the API container is up.
