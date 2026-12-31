PYTHON ?= python3
VERSION := $(shell cat .python-version)
VENV_PYTHON := .venv/bin/python

.PHONY: setup check

# The development harness has no dependencies outside the standard library.
setup:
	@test "$$($(PYTHON) -I -c 'import platform; print(platform.python_version())')" = "$(VERSION)" || \
		{ echo "Python $(VERSION) required. Set PYTHON to its executable."; exit 1; }
	@test -x $(VENV_PYTHON) || $(PYTHON) -I -m venv --without-pip .venv
	@$(VENV_PYTHON) -I -c 'import sys, platform; sys.exit(0 if sys.prefix != sys.base_prefix and platform.python_version() == "$(VERSION)" else "Check .venv and .python-version")'

check: setup
	$(VENV_PYTHON) -I -m unittest discover -s tests -v
