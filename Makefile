.DEFAULT_GOAL := help
.PHONY: help test verify check deploy box-test

OMP_NUM_THREADS ?= 1
MKL_NUM_THREADS ?= 1
UNITTEST_ARGS ?= -v

help:
	@$(info make compare-six and compare-existing run six pairs. make compare-sassec runs audioeval-rs on all 182.)
	@$(info make verify (or check) waits for hosted checks at HEAD and compares the report with published main.)
	@$(info make test runs the PyTorch feature and gradient checks on CI or a warm Python devbox.)
	@$(info make box-test installs the locked environment with uv and runs every checkout test on a Linux devbox or CI worker.)

verify:
	@bakery ci-wait -workflow 'First-slice verification'
	@gh api 'repositories/1494958476/contents/docs/research.md?ref=main' --jq 'if .sha == "$(shell git hash-object docs/research.md)" then .html_url else error("The published report differs from the local file") end'

check: verify

test:
	@uv run --locked --no-sync python experiments/first-slice/run.py --torch-only

box-test:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make box-test runs on a Linux devbox or CI worker, not $$(uname -s); run it through devbox run" >&2; exit 2; }
	@command -v uv >/dev/null || { echo "BLOCKED install uv before running make box-test" >&2; exit 2; }
	@# A caller that sets UV_PYTHON, such as CI or a devbox, has chosen the interpreter.
	test -n "$${UV_PYTHON:-}" || uv python install
	uv sync --locked --extra metrics
	@uv run --locked --offline --no-sync python -I -c 'import platform, torch; print("Python", platform.python_version(), "(.python-version $(shell cat .python-version)) Torch", torch.__version__)'
	OMP_NUM_THREADS="$(OMP_NUM_THREADS)" MKL_NUM_THREADS="$(MKL_NUM_THREADS)" uv run --locked --offline --no-sync python -W default -W "ignore:Short clip" -m unittest discover -s tests $(UNITTEST_ARGS) || { echo "FAIL make box-test: unittest exit $$?" >&2; exit 1; }

deploy:
	@$(error The metric library has no deployable service)

.PHONY: compare-six compare-existing compare-sassec require-staging
require-staging:
	@test -n "$$DEVBOX_DATA_DIR" && test -n "$$DEVBOX_OUT_DIR" || { \
	    echo "Set DEVBOX_DATA_DIR and DEVBOX_OUT_DIR for this experiment." >&2; exit 2; }

compare-six: require-staging
	@uv run --locked --no-sync python experiments/six-pairs/compare.py

# The McGill and SASSEC CI jobs set up no uv. These two standard-library launchers keep python3.
compare-existing: require-staging
	@python3 experiments/six-pairs/alternatives.py

compare-sassec: require-staging
	@python3 experiments/six-pairs/sassec.py

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make compile-times times first and later calls with and without torch.compile, on a Linux devbox with g++ and Python headers."
	@echo "make lock refreshes uv.lock with the reviewed installer."
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

COMPILE_TIMES_THREADS ?= 1 8
COMPILE_TIMES_ARGS ?=
.PHONY: compile-times
compile-times:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make compile-times runs on a Linux devbox or CI worker, not $$(uname -s); run it through devbox run" >&2; exit 2; }
	@uv sync --quiet --locked --extra metrics
	@grep -m1 'model name' /proc/cpuinfo
	@set -e; for threads in $(COMPILE_TIMES_THREADS); do for backward in "" --backward; do \
		uv run --locked --offline --no-sync python -I benchmarks/compile_times.py --threads $$threads $$backward $(COMPILE_TIMES_ARGS); done; done

.PHONY: cite update-citation check-deps audit check-uv
cite update-citation check-deps audit: check-uv
check-uv:
	@test "$$(uv --version | cut -d' ' -f2)" = "0.13.10" || { echo "Expected uv 0.13.10" >&2; exit 2; }

cite:
	@uv run --no-build --script scripts/citation.py --bibtex

update-citation:
	@uv run --no-build --script scripts/citation.py --write

check-deps:
	@PYTHONDONTWRITEBYTECODE=1 uv run --no-project --no-build python -B scripts/test_dependency_refs.py
	@uv run --no-build --script scripts/dependencies.py

audit:
	@uv run --no-build --script scripts/dependencies.py --audit

.PHONY: lock
lock: check-uv
	@uv lock

.PHONY: clean-tones clean-tone-signs
help: clean-tones-help
.PHONY: clean-tones-help
clean-tones-help:
	@echo "make clean-tones reruns the clean-tone gradient study on a warm Python devbox, in about 20 minutes."
	@echo "make clean-tone-signs reruns only its study of why the 2f gradient jumps."

SIGN_RUNS = "signs.py 440 751" "signs.py 997 1000" "signs.py harmonics vibrato"

clean-tone-signs:
	@uv sync --locked --no-dev --no-install-project
	@cd experiments/clean-tones && export PYTHONPATH=../..; pids=; \
	for args in $(SIGN_RUNS); do \
	    ../../.venv/bin/python -W ignore $$args & pids="$$pids $$!"; done; \
	status=0; for pid in $$pids; do wait $$pid || status=1; done; exit $$status

clean-tones:
	@uv sync --locked --no-dev --no-install-project
	@uv pip install --no-config --python .venv --no-deps --only-binary :all: --require-hashes -r experiments/clean-tones/requirements.txt
	@cd experiments/clean-tones && export PYTHONPATH=../..; pids=; \
	for args in $(SIGN_RUNS) $(foreach k,0 1 2 3 4 5 6 7,"paper.py $(k) 8") $(foreach k,0 1 2 3 4 5 6 7,"orientation.py $(k) 8"); do \
	    ../../.venv/bin/python -W ignore $$args & pids="$$pids $$!"; done; \
	status=0; for pid in $$pids; do wait $$pid || status=1; done; exit $$status

.PHONY: precision-search
help: precision-search-help
.PHONY: precision-search-help
precision-search-help:
	@echo "make precision-search compares scores and derivatives with high-precision values on a warm Python devbox, in about 5 minutes."

# Seconds for the state walks, clips and each stage sweep, and the first seed.
# Set TORCH=2.14.1 to replace the locked CPU wheel with the one pinned in torch-2.14.1.txt.
# Set REPLAY to comma-separated clip seeds or files, such as flagged.txt, to diagnose those clips as well.
STATE_SECONDS ?= 30
CLIP_SECONDS ?= 120
STAGE_SECONDS ?= 20
SEED ?= 200000

precision-search:
	@uv sync --locked --extra metrics --no-install-project
	@uv pip install --no-config --python .venv --no-deps --only-binary :all: --require-hashes -r experiments/precision-search/requirements.txt
	$(if $(TORCH),@uv pip install --no-config --python .venv --no-deps --only-binary :all: --require-hashes -r experiments/precision-search/torch-$(TORCH).txt)
	@cd experiments/precision-search && export PYTHONPATH=../..; run="../../.venv/bin/python -W ignore"; status=0; \
	$$run controls.py || status=1; \
	$$run state.py $(STATE_SECONDS) $(SEED) || status=1; \
	$$run clips.py $(CLIP_SECONDS) $(SEED) || status=1; \
	PREC=4000 $$run stages.py $(STAGE_SECONDS) $(SEED) || status=1; \
	$(if $(REPLAY),$$run explain.py $(REPLAY) || status=1;) exit $$status

.PHONY: check-workflows
help: check-workflows-help
.PHONY: check-workflows-help
check-workflows-help:
	@echo "make check-workflows checks the rules every GitHub workflow must keep, and the code shared with torchzimtohrli."

check-workflows:
	@python3 -B scripts/test_workflows.py
	@python3 -B tests/test_shared_with_torchzimtohrli.py
