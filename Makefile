#!/usr/bin/make -f
# Makefile for audiff
#
# lower-case targets run isolated inside Docker/Podman (no host Rust toolchain needed).
# UPPER_CASE targets run directly on the host using the local cargo/rustc installation.

CWD ?= $(CURDIR)

ifeq ($(OS),Windows_NT)
	DOCKER ?= docker
	DOCKER_USER_FLAGS ?=
else
	DOCKER ?= $(if $(shell command -v docker 2>/dev/null),docker,podman)
	ifneq ($(findstring podman,$(DOCKER)),)
		DOCKER_USER_FLAGS ?= --userns=keep-id
	else
		DOCKER_USER_FLAGS ?= --user $(shell id -u):$(shell id -g)
	endif
endif

DOCKER_IMAGE_TAG ?= audiff:dev
DOCKER_RUNTIME_IMAGE_TAG ?= audiff
DOCKER_TARGET_VOLUME ?= audiff-target

DOCKER_SECURITY_FLAGS := \
	--rm \
	--cap-drop=ALL \
	--security-opt=no-new-privileges \
	$(DOCKER_USER_FLAGS)

DOCKER_RUN_RO := $(DOCKER) run $(DOCKER_SECURITY_FLAGS) \
	--network=none \
	-e CARGO_NET_OFFLINE=true \
	-v "$(CWD):/src/audiff:ro" \
	-v "$(DOCKER_TARGET_VOLUME):/target" \
	$(DOCKER_IMAGE_TAG)

DOCKER_RUN_RW := $(DOCKER) run $(DOCKER_SECURITY_FLAGS) \
	--network=none \
	-e CARGO_NET_OFFLINE=true \
	-v "$(CWD):/src/audiff:rw" \
	-v "$(DOCKER_TARGET_VOLUME):/target" \
	$(DOCKER_IMAGE_TAG)

.DEFAULT_GOAL := help

help: ## Show available targets
	@for ML in $(MAKEFILE_LIST); do \
		grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $$ML | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-24s\033[0m %s\n", $$1, $$2}'; \
	done
.PHONY: help

# ---------------------------------------------------------------------------
# Container (Docker/Podman) targets
# ---------------------------------------------------------------------------

create-image: ## Build the isolated dev container image (pre-fetches crates)
	@$(DOCKER) build --target dev -t $(DOCKER_IMAGE_TAG) .
.PHONY: create-image

docker-image: ## Build the minimal runnable audiff container image
	@$(DOCKER) build -t $(DOCKER_RUNTIME_IMAGE_TAG) .
.PHONY: docker-image

build: create-image ## Build CLI binary offline in a container
	@$(DOCKER_RUN_RO) make BUILD
.PHONY: build

test: create-image ## Run all unit and integration tests offline in a container
	@$(DOCKER_RUN_RO) make TEST
.PHONY: test

lint: create-image ## Run rustfmt check and clippy offline in a container
	@$(DOCKER_RUN_RO) make LINT
.PHONY: lint

fmt: create-image ## Format source files in a container
	@$(DOCKER_RUN_RW) make FMT
.PHONY: fmt

# ---------------------------------------------------------------------------
# Host targets (using local cargo/rustc)
# ---------------------------------------------------------------------------

BUILD: ## Build release binary on host
	cargo build --release
.PHONY: BUILD

BUILD_LIB: ## Build library-only (no CLI dependencies) on host
	cargo check --no-default-features
.PHONY: BUILD_LIB

TEST: ## Run tests on host (full + library-only)
	cargo test
	cargo test --no-default-features --lib
.PHONY: TEST

LINT: ## Check formatting and clippy warnings on host
	cargo fmt --all -- --check
	cargo clippy --all-targets -- -D warnings
	cargo clippy --no-default-features --lib -- -D warnings
.PHONY: LINT

FMT: ## Format code on host
	cargo fmt --all
.PHONY: FMT
