.PHONY: setup up down build-ui build-qualcomm build-qairt build-qaihub build-hailo build-nxp build-deepx build-onnx test audit-deps reference-example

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

build-qairt: build-qualcomm

build-qaihub: setup
	docker compose -f vendor_containers/qaihub/compose.yaml build qaihub

build-hailo: setup
	./scripts/setup.sh hailo
	docker compose -f vendor_containers/hailo/compose.yaml build hailo

build-nxp: setup
	docker compose -f vendor_containers/nxp/compose.yaml build nxp

build-deepx: setup
	docker compose -f vendor_containers/deepx/compose.yaml build deepx

build-onnx: setup
	docker compose -f vendor_containers/onnx/compose.yaml build onnx

test:
	docker compose run --rm --no-deps -v "$(PWD)/tests:/workspace/tests:ro" ui python -m unittest discover -s tests -v

audit-deps:
	python3 scripts/security_audit.py

reference-example:
	python3 scripts/generate_reference_example.py --output-dir examples/reference
