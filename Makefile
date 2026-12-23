.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

help:
	@$(info make compare-six and compare-existing run six pairs. make compare-sassec runs audioeval-rs on all 182.)
	@$(info make verify (or check) waits for hosted checks at HEAD and compares the report with published main.)
	@$(info make test runs the PyTorch feature and gradient checks on CI or a warm Python devbox.)

verify:
	@bakery ci-wait -workflow 'First-slice verification'
	@gh api 'repositories/1494958476/contents/docs/research.md?ref=main' --jq 'if .sha == "$(shell git hash-object docs/research.md)" then .html_url else error("The published report differs from the local file") end'

check: verify

test:
	@python3 experiments/first-slice/run.py --torch-only

deploy:
	@$(error The metric library has no deployable service)

.PHONY: compare-six compare-existing compare-sassec require-staging
require-staging:
	@test -n "$$DEVBOX_DATA_DIR" && test -n "$$DEVBOX_OUT_DIR" || { \
	    echo "Set DEVBOX_DATA_DIR and DEVBOX_OUT_DIR for this experiment." >&2; exit 2; }

compare-six: require-staging
	@python3 experiments/six-pairs/compare.py

compare-existing: require-staging
	@python3 experiments/six-pairs/alternatives.py

compare-sassec: require-staging
	@python3 experiments/six-pairs/sassec.py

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

.PHONY: clean-tones
clean-tones:
	@uv sync --locked --no-dev --no-install-project
	@uv pip install --no-config --python .venv --no-deps --only-binary :all: --require-hashes -r experiments/clean-tones/requirements.txt
	@cd experiments/clean-tones && export PYTHONPATH=../..; pids=; \
	for args in "signs.py 440 751" "signs.py 997 1000" $(foreach k,0 1 2 3 4 5 6 7,"orientation.py $(k) 8"); do \
	    ../../.venv/bin/python -W ignore $$args & pids="$$pids $$!"; done; \
	status=0; for pid in $$pids; do wait $$pid || status=1; done; exit $$status

.PHONY: clean-tones-calibrate
clean-tones-calibrate:
	@uv sync --locked --no-dev --no-install-project
	@pids=; for k in 0 1 2 3 4 5 6 7; do .venv/bin/python -W ignore experiments/clean-tones/calibrate.py $$k 8 & pids="$$pids $$!"; done; \
	status=0; for pid in $$pids; do wait $$pid || status=1; done; exit $$status
