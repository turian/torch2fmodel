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

# Run the Torch 2.8.0 floor of platform-smoke.yml against the published 0.9.6 wheel,
# on the interpreter the box provides (it does not download Python 3.11.14).
# Evidence only; this branch is not for merging.
FLOOR_WHEEL = torch2fmodel-0.9.6-py3-none-any.whl
FLOOR_URL = https://files.pythonhosted.org/packages/e8/f0/2374019866d681cf9299f2434d2a605d72f42a65fdf19a66af97dea31d73/$(FLOOR_WHEEL)
FLOOR_SHA = 7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f
FLOOR_PIP = uv --no-config pip install --python "$$py" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match

.PHONY: floor-test
floor-test:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make floor-test runs on a Linux devbox" >&2; exit 2; }
	@set -eu; work=$$(mktemp -d); py="$$work/venv/bin/python"; root="$$PWD"; \
	uv venv "$$work/venv"; \
	"$$py" -I -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$(FLOOR_URL)" "$$work/$(FLOOR_WHEEL)"; \
	echo "$(FLOOR_SHA)  $$work/$(FLOOR_WHEEL)" | sha256sum --strict --check; \
	$(FLOOR_PIP) --require-hashes -r "$$root/floor-base.txt"; \
	printf 'torch2fmodel @ file://%s --hash=sha256:%s\n' "$$work/$(FLOOR_WHEEL)" "$(FLOOR_SHA)" > "$$work/wheel.txt"; \
	uv --no-config pip install --python "$$py" --no-index --no-deps --require-hashes -r "$$work/wheel.txt"; \
	cd "$$work"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; \
	"$$py" -I -c "import importlib.util, platform, torch, torch2fmodel; assert importlib.util.find_spec('torchmetrics') is None; assert torch.__version__ == '2.8.0+cpu'; assert torch2fmodel.__file__.startswith('$$work'); print('base floor, Python', platform.python_version(), torch.__version__, torch2fmodel.__version__, torch2fmodel.__file__)"; \
	for p in test_api.py test_compat_safety.py test_compile_contract.py; do "$$py" -I -m unittest discover -s "$$root/tests" -p "$$p"; done; \
	$(FLOOR_PIP) --require-hashes -r "$$root/floor-metrics.txt"; \
	uv --no-config pip check --python "$$py"; \
	command -v addr2line || echo "addr2line: missing"; \
	status=0; "$$py" -I -m unittest discover -s "$$root/tests" || status=$$?; \
	echo "floor full suite exit $$status"; exit $$status
