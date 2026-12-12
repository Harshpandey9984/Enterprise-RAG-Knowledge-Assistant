.PHONY: up down logs test lint eval seed

up:
	docker compose up --build -d

down:
	docker compose down -v

logs:
	docker compose logs -f api

test:
	pytest -v

lint:
	ruff check app tests scripts

eval:
	python -m scripts.run_eval --backend offline

seed:
	python -m scripts.seed_sample_docs --base-url http://localhost:8000
