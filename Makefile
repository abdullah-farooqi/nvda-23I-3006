test:      # the repo is mounted read-only so deployment/monitoring/script tests can read the files the image does not contain
	docker compose run --rm --no-deps -v "$(CURDIR):/app:ro" -e PYTHONDONTWRITEBYTECODE=1 app python -m pytest -q -p no:cacheprovider tests
train:     # stop the app first (single writer on the evidence volume); restart reloads the serving model
	-docker compose stop app
	docker compose run --rm --no-deps app python -m nvda.train
	-docker compose start app
