.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

help:
	@$(info make compare-six and compare-existing run the upstream scorers using devbox data.)
	@$(info make verify (or check) checks the report against published main after merge.)
	@$(info make test and make deploy are unavailable while the project contains research only.)

verify:
	@gh api 'repos/turian/2f-model/contents/2f-model-research.md?ref=main' --jq 'if .sha == "$(shell git hash-object 2f-model-research.md)" then .html_url else error("The published report differs from the local file") end'

check: verify

test:
	@$(error The scorer and its test suite have not been implemented)

deploy:
	@$(error This research repository has no deployable service)

.PHONY: compare-six
compare-six:
	@go run ./experiments/six-pairs/run.go

.PHONY: compare-existing
compare-existing:
	@go run ./experiments/six-pairs/run.go alternatives

.PHONY: torchlean-smoke
torchlean-smoke:
	@go run ./experiments/torchlean/run.go
