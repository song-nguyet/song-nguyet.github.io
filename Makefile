SHELL := /bin/sh
PYTHON ?= python3
REPRO_WORKDIR ?= .repro

.PHONY: repro repro-clean audit help

help:
	@echo "make repro        Reproduce the three headline JKO v5.0.0 results on CPU"
	@echo "make repro-clean  Delete the .repro/ workspace (sources, cache, logs)"
	@echo "make audit        Run the comprehensive internal repo audit"

repro:
	$(PYTHON) repro/run.py --workdir "$(REPRO_WORKDIR)"

repro-clean:
	rm -rf "$(REPRO_WORKDIR)"

audit:
	$(PYTHON) bench/full_audit.py --root .
