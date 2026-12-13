.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

help:
	@$(info make verify (or check) compares the local research report with the published GitHub blob.)
	@$(info make test and make deploy are unavailable while the project contains research only.)

verify:
	@gh api 'repos/turian/2f-model/contents/2f-model-research.md?ref=main' --jq 'if .sha == "$(shell git hash-object 2f-model-research.md)" then .html_url else error("The published report differs from the local file") end'

check: verify

test:
	@$(error The scorer and its test suite have not been implemented)

deploy:
	@$(error This research repository has no deployable service)
