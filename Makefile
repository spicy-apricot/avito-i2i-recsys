PYTHON ?= python3.11
ARCHIVE ?= $(HOME)/Downloads/public_dataset.zip

.PHONY: setup baseline evaluate
setup: .venv/bin/python
	.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
	.venv/bin/python scripts/prepare.py "$(ARCHIVE)"

.venv/bin/python:
	$(PYTHON) -m venv .venv

baseline:
	.venv/bin/python -m recsys

evaluate:
	.venv/bin/python -m recsys.evaluate
