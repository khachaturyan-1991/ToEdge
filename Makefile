.PHONY: setup up down build-ui web web-dev build-qualcomm build-qairt build-qaihub build-hailo build-nxp build-deepx build-axelera build-onnx test audit-deps reference-example

setup:
	./setup.sh

up: setup
	docker compose up -d

down:
	docker compose down

build-ui: setup
	docker compose up -d --build ui

# Build the web interface into frontend/dist (served at /app/ by `python -m app.main`).
web:
	npm --prefix frontend ci --no-audit --no-fund
	npm --prefix frontend run build

# Hot-reloading web interface on :5173, proxying /api to the app on :8080.
web-dev:
	npm --prefix frontend run dev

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

build-axelera: setup
	docker compose -f vendor_containers/axelera/compose.yaml build axelera

build-onnx: setup
	docker compose -f vendor_containers/onnx/compose.yaml build onnx

test: setup
	docker compose run --rm --no-deps \
		-v "$(PWD)/tests:/workspace/tests:ro" \
		-v "$(PWD)/scripts:/workspace/scripts:ro" \
		-v "$(PWD)/Makefile:/workspace/Makefile:ro" \
		-v "$(PWD)/compose.yaml:/workspace/compose.yaml:ro" \
		-v "$(PWD)/Dockerfile.ui:/workspace/Dockerfile.ui:ro" \
		-v "$(PWD)/.gitignore:/workspace/.gitignore:ro" \
		-v "$(PWD)/LICENSE:/workspace/LICENSE:ro" \
		-v "$(PWD)/README.md:/workspace/README.md:ro" \
		-v "$(PWD)/VERSION:/workspace/VERSION:ro" \
		-v "$(PWD)/.env.example:/workspace/.env.example:ro" \
		-v "$(PWD)/startapp.sh:/workspace/startapp.sh:ro" \
		-v "$(PWD)/setup.sh:/workspace/setup.sh:ro" \
		-v "$(PWD)/THIRD_PARTY_NOTICES.md:/workspace/THIRD_PARTY_NOTICES.md:ro" \
		-v "$(PWD)/SECURITY.md:/workspace/SECURITY.md:ro" \
		-v "$(PWD)/SECURITY_AUDIT.md:/workspace/SECURITY_AUDIT.md:ro" \
		-v "$(PWD)/CONTRIBUTING.md:/workspace/CONTRIBUTING.md:ro" \
		-v "$(PWD)/CHANGELOG.md:/workspace/CHANGELOG.md:ro" \
		ui python -B -m unittest discover -s tests -v

audit-deps:
	python3 scripts/security_audit.py

reference-example:
	python3 scripts/generate_reference_example.py --output-dir examples/reference
