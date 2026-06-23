# j.a.r.v.i.s — local dev (Postgres, Redis, Qdrant + jarvisd)

SHELL := /bin/bash

.PHONY: help \
        infra-up infra-down infra-logs infra-status infra-reset \
        wait-infra dev server demo build test fmt

# Colors
BLUE := $(shell printf '\033[0;34m')
GREEN := $(shell printf '\033[0;32m')
YELLOW := $(shell printf '\033[0;33m')
RED := $(shell printf '\033[0;31m')
NC := $(shell printf '\033[0m')

DOCKER_DIR := .docker
COMPOSE := docker compose -f $(DOCKER_DIR)/docker-compose.yaml

# Load .env when present (e.g. OPENAI_API_KEY)
ifneq (,$(wildcard .env))
include .env
export
endif

# Defaults for local .docker stack (override via env or .env)
export JARVIS_DATABASE_URL ?= postgres://postgres:postgres@127.0.0.1:5432/jarvis
export REDIS_URL ?= redis://127.0.0.1:6379/
export QDRANT_URL ?= http://127.0.0.1:6334
export QDRANT_COLLECTION ?= jarvis_mem
export QDRANT_DIMS ?= 1536
export JARVIS_TURNS_ENABLED ?= 1
export JARVIS_BIND_ADDR ?= 127.0.0.1:8080
export JARVIS_GRAPHITI_URL ?= http://127.0.0.1:8000

.DEFAULT_GOAL := help

##@ General

help: ## Display this help
	@awk 'BEGIN {FS = ":.*##"; printf "\n${BLUE}j.a.r.v.i.s dev${NC}\n\n${BLUE}Usage:${NC}\n  make ${GREEN}<target>${NC}\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  ${GREEN}%-22s${NC} %s\n", $$1, $$2 } /^##@/ { printf "\n${YELLOW}%s${NC}\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Infrastructure

infra-up: ## Start Postgres, Redis, Qdrant, Neo4j, and Graphiti (.docker/)
	@echo "${BLUE}Starting Jarvis dev infrastructure...${NC}"
	$(COMPOSE) up -d
	@echo "${GREEN}✓ Infrastructure started${NC}"
	@echo "${YELLOW}Services:${NC}"
	@echo "  - PostgreSQL:  localhost:5432 (database: jarvis)"
	@echo "  - Redis:       localhost:6379"
	@echo "  - Qdrant:      gRPC localhost:6334, dashboard http://localhost:6333"
	@echo "  - Neo4j:       browser http://localhost:7474 (bolt :7687)"
	@echo "  - Graphiti:    http://localhost:8000 (needs OPENAI_API_KEY for ingest)"

infra-down: ## Stop dev infrastructure
	@echo "${BLUE}Stopping Jarvis dev infrastructure...${NC}"
	$(COMPOSE) down
	@echo "${GREEN}✓ Infrastructure stopped${NC}"

infra-logs: ## Follow infrastructure logs
	$(COMPOSE) logs -f

infra-status: ## Show infrastructure container status
	@$(COMPOSE) ps

infra-reset: ## Stop infra and remove volumes (destructive)
	@echo "${RED}Removing Jarvis dev volumes...${NC}"
	$(COMPOSE) down -v
	@echo "${GREEN}✓ Infrastructure reset${NC}"

wait-infra: infra-up ## Wait until Postgres, Redis, Qdrant, and Graphiti accept connections (up to 120s)
	@echo "${BLUE}Waiting for Postgres (5432), Redis (6379), Qdrant (6334), Graphiti (8000)...${NC}"
	@ports_ok() { \
		timeout 1 bash -c 'echo >/dev/tcp/127.0.0.1/5432' 2>/dev/null \
			&& timeout 1 bash -c 'echo >/dev/tcp/127.0.0.1/6379' 2>/dev/null \
			&& timeout 1 bash -c 'echo >/dev/tcp/127.0.0.1/6334' 2>/dev/null \
			&& timeout 1 bash -c 'echo >/dev/tcp/127.0.0.1/8000' 2>/dev/null; \
	}; \
	if ! ports_ok; then \
		for i in $$(seq 1 120); do \
			if ports_ok; then break; fi; \
			if [ $$i -eq 120 ]; then \
				echo "${RED}Timed out waiting for dev infrastructure.${NC}"; \
				echo "${YELLOW}Try:${NC} make infra-status"; \
				exit 1; \
			fi; \
			sleep 1; \
		done; \
	fi
	@echo "${GREEN}✓ Infrastructure ready${NC}"

##@ Application

build: ## Build jarvisd binary
	cargo build --bin jarvisd

server: ## Run jarvisd (infra must already be up; set OPENAI_API_KEY in .env)
	@$(MAKE) check-openai
	@echo "${BLUE}Starting jarvisd on $(JARVIS_BIND_ADDR)...${NC}"
	cargo run --bin jarvisd

dev: wait-infra ## Start infra, wait for health, then run jarvisd
	@$(MAKE) check-openai
	@echo "${BLUE}Starting jarvisd on $(JARVIS_BIND_ADDR)...${NC}"
	cargo run --bin jarvisd

demo: wait-infra ## Run full_stack_demo example (needs OPENAI_API_KEY)
	@$(MAKE) check-openai
	cargo run --example full_stack_demo

check-openai:
	@if [ "$(JARVIS_TURNS_ENABLED)" = "0" ]; then exit 0; fi; \
	if [ -z "$$OPENAI_API_KEY" ]; then \
		echo "${RED}OPENAI_API_KEY is required for turns (default JARVIS_TURNS_ENABLED=1).${NC}"; \
		echo "${YELLOW}Add it to .env or export it, or run with JARVIS_TURNS_ENABLED=0.${NC}"; \
		exit 1; \
	fi

##@ Quality

fmt: ## Format Rust sources
	cargo fmt

test: ## Run unit tests
	cargo test
