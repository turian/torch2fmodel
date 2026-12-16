.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

help:
	@$(info make compare-six and compare-existing run six pairs. make compare-sassec runs audioeval-rs on all 182.)
	@$(info make torchlean-smoke runs the pinned TorchLean experiment on devbox.)
	@$(info make verify (or check) checks the report against published main after merge.)
	@$(info make test runs the PyTorch feature and gradient checks on CI or a warm Python devbox.)

verify:
	@gh api 'repositories/1494958476/contents/docs/research.md?ref=main' --jq 'if .sha == "$(shell git hash-object docs/research.md)" then .html_url else error("The published report differs from the local file") end'

check: verify

test:
	@python3 experiments/first-slice/run.py --torch-only

deploy:
	@$(error The metric library has no deployable service)

.PHONY: compare-six compare-existing compare-sassec torchlean-smoke require-staging
require-staging:
	@test -n "$$DEVBOX_DATA_DIR" && test -n "$$DEVBOX_OUT_DIR" || { \
	    echo "Set DEVBOX_DATA_DIR and DEVBOX_OUT_DIR for this experiment." >&2; exit 2; }

compare-six: require-staging
	@python3 experiments/six-pairs/compare.py

compare-existing: require-staging
	@python3 experiments/six-pairs/alternatives.py

compare-sassec: require-staging
	@python3 experiments/six-pairs/sassec.py

torchlean-smoke: require-staging
	@if test -e "$$DEVBOX_DATA_DIR/first-slice"; then \
	    python3 experiments/first-slice/run.py; \
	else \
	    python3 experiments/torchlean/run.py; \
	fi

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make lock refreshes uv.lock with the reviewed installer."
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

.PHONY: cite update-citation check-deps audit check-uv
cite update-citation check-deps audit: check-uv
check-uv:
	@test "$$(uv --version | cut -d' ' -f2)" = "0.13.10" || { echo "Expected uv 0.13.10" >&2; exit 2; }

cite:
	@uv run --no-build --script scripts/citation.py --bibtex

update-citation:
	@uv run --no-build --script scripts/citation.py --write

check-deps:
	@python3 -B scripts/test_dependency_refs.py
	@uv run --no-build --script scripts/dependencies.py

audit:
	@uv run --no-build --script scripts/dependencies.py --audit

.PHONY: lock
lock: check-uv
	@uv lock
