.DEFAULT_GOAL := help
.PHONY: help env build test clean clean-data

BUILD_DIR := build/main

help: ## Show this help
	@echo "Usage: make <target>"
	@echo
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-10s %s\n", $$1, $$2}'

env: ## Python environment (.venv) from pyproject.toml + uv.lock
	uv sync

build: ## Native build into build/main (all build dirs live under build/<name>/)
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD_DIR) --parallel

test: build ## Build, then run every test (seconds)
	ctest --test-dir $(BUILD_DIR) --output-on-failure -j8 --timeout 60

clean: ## Remove build/main
	cmake -E remove_directory $(BUILD_DIR)

clean-data: RUN :=
clean-data: ## Preview Gumbel run cleanup: RUN=path; ARGS="--apply --drop-replay" to discard replay
	@test -n "$(RUN)" || { echo 'Usage: make clean-data RUN=path [ARGS="--apply --drop-replay"]'; exit 2; }
	@.venv/bin/python -m apps.gumbel_nn_combat_expert_iteration.tools.cleanup "$(RUN)" $(ARGS)

# Browser WASM backend for combat inspection. Activate Emscripten before building.
LIGHTSPEED ?= $(abspath ../lightspeed)
WASM_BUILD_DIR ?= build/gumbel-wasm
.PHONY: pages-wasm
pages-wasm: ## Compile current simulator, encodings and inspection Session to browser WASM
	@cmake_bin=$$(command -v cmake); \
	emcmake "$$cmake_bin" -S apps/combat_inspector/wasm -B "$(WASM_BUILD_DIR)" -DCMAKE_BUILD_TYPE=Release -DSTS_LIGHTSPEED_DIR="$(LIGHTSPEED)" && \
	"$$cmake_bin" --build "$(WASM_BUILD_DIR)" --parallel 4


VOI_WASM_BUILD_DIR ?= build/voi-wasm
.PHONY: voi-wasm
voi-wasm: ## Compile the VOI combat session to browser WASM
	@cmake_bin=$$(command -v cmake); \
	emcmake "$$cmake_bin" -S apps/voi_combat/wasm -B "$(VOI_WASM_BUILD_DIR)" -DCMAKE_BUILD_TYPE=Release -DSTS_LIGHTSPEED_DIR="$(LIGHTSPEED)" && \
	"$$cmake_bin" --build "$(VOI_WASM_BUILD_DIR)" --parallel 4

TURN_TREE_WASM_BUILD_DIR ?= build/turn-tree-wasm
.PHONY: turn-tree-wasm
turn-tree-wasm: ## Compile the turn tree's simulator and network bridge to browser WASM
	@cmake_bin=$$(command -v cmake); \
	emcmake "$$cmake_bin" -S apps/turn_tree/wasm -B "$(TURN_TREE_WASM_BUILD_DIR)" -DCMAKE_BUILD_TYPE=Release -DSTS_LIGHTSPEED_DIR="$(LIGHTSPEED)" && \
	"$$cmake_bin" --build "$(TURN_TREE_WASM_BUILD_DIR)" --parallel 4

BAYESIAN_TREE_WEB_DIR ?= build/bayesian-tree-web
ADDR ?= 127.0.0.1:8008
PYODIDE_DIR ?= build/voi-wasm/pyodide
PYTHON ?= .venv/bin/python
.PHONY: bayesian-tree-web
bayesian-tree-web: ## Rebuild and serve the static Bayesian tree explorer (ADDR=ip:port)
	@addr="$(ADDR)"; host="$${addr%:*}"; port="$${addr##*:}"; \
	test -n "$$host" && test "$$host" != "$$addr" && test -n "$$port" || { echo 'Usage: make bayesian-tree-web ADDR=ip:port'; exit 2; }; \
	rm -rf "$(BAYESIAN_TREE_WEB_DIR)"; \
	if [ -n "$(PYODIDE_DIR)" ] && [ -d "$(PYODIDE_DIR)" ]; then \
		"$(PYTHON)" -m apps.bayesian_tree_explorer.package_web --out "$(BAYESIAN_TREE_WEB_DIR)" --pyodide "$(PYODIDE_DIR)"; \
	else \
		"$(PYTHON)" -m apps.bayesian_tree_explorer.package_web --out "$(BAYESIAN_TREE_WEB_DIR)"; \
	fi && \
	"$(PYTHON)" -m apps.voi_explorer.serve_web "$(BAYESIAN_TREE_WEB_DIR)" --host "$$host" --port "$$port"
