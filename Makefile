test:
	docker compose run --rm --no-deps app python -m pytest -q tests
train:     # stop the app first (single writer on the evidence volume); restart reloads the serving model
	-docker compose stop app
	docker compose run --rm --no-deps app python -m nvda.train
	-docker compose start app
