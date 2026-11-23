.PHONY: setup up down build-ui build-qualcomm build-hailo test

setup:
	./setup.sh

up: setup
	docker compose up -d

down:
	docker compose down

build-ui: setup
	docker compose up -d --build ui

build-qualcomm: setup
	./scripts/setup.sh qualcomm
	docker compose -f vendor_containers/qualcomm/compose.yaml build qairt

build-hailo: setup
	./scripts/setup.sh hailo
	docker compose -f vendor_containers/hailo/compose.yaml build hailo

build-nxp: setup
	docker compose -f vendor_containers/nxp/compose.yaml build nxp

test:
	docker compose run --rm --no-deps -v "$(PWD)/tests:/workspace/tests:ro" ui python -m unittest discover -s tests -v
