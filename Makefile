test:
	docker compose run --rm --no-deps app python -m pytest -q tests
train:
	docker compose run --rm --no-deps app python -m nvda.train
