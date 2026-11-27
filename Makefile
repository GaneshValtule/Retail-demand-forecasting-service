# Convenience targets. Every recipe is a single plain command, so Windows users
# without make can copy the line shown in the comment above each target
# (PowerShell: replace `RF_DEMO=1 cmd` with `$env:RF_DEMO=1; cmd`, and `$(CURDIR)` with `${PWD}`).
.PHONY: help build up down logs ps test demo backtest simulate loadtest lint-compose

COMPOSE ?= docker compose
CLI = python -m retail_forecast.cli

help:
	@grep -E '^#> ' Makefile | sed 's/^#> //'

#> build         docker compose build
build:
	$(COMPOSE) build

#> up            docker compose up -d --build
up:
	$(COMPOSE) up -d --build

#> down          docker compose down            (add -v to also delete the data volumes)
down:
	$(COMPOSE) down

#> logs          docker compose logs -f --tail=200
logs:
	$(COMPOSE) logs -f --tail=200

#> ps            docker compose ps
ps:
	$(COMPOSE) ps

#> test          docker build --target base -t rf-base:dev . && docker run --rm -v "$(CURDIR):/app" -w /app -e PYTHONPATH=/app/src rf-base:dev pytest
test:
	docker build --target base -t rf-base:dev . && docker run --rm -v "$(CURDIR):/app" -w /app -e PYTHONPATH=/app/src rf-base:dev pytest

#> demo          RF_DEMO=1 docker compose up -d --build   (synthetic data, no M5 download needed)
demo:
	RF_DEMO=1 $(COMPOSE) up -d --build

#> backtest      docker compose run --rm scheduler python -m retail_forecast.cli backtest   (reports in ./data/reports)
backtest:
	$(COMPOSE) run --rm scheduler $(CLI) backtest

#> simulate      docker compose run --rm scheduler python -m retail_forecast.cli simulate   (reports in ./data/reports)
simulate:
	$(COMPOSE) run --rm scheduler $(CLI) simulate

#> loadtest      docker compose exec api python scripts/loadtest.py --base-url http://localhost:8000 --concurrency 20 --duration 30
loadtest:
	$(COMPOSE) exec api python scripts/loadtest.py --base-url http://localhost:8000 --concurrency 20 --duration 30

#> lint-compose  docker compose config -q && docker compose --env-file .env.example config -q
lint-compose:
	$(COMPOSE) config -q && $(COMPOSE) --env-file .env.example config -q
