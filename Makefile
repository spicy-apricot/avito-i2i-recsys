PYTHON ?= python3.11
ARCHIVE ?= $(HOME)/Downloads/public_dataset.zip
START_HOUR ?= -24
END_HOUR ?= $(START_HOUR)

.PHONY: setup baseline evaluate compare views compare-peers peer-views peer-messages graph item-stats five-anchors pointwise-data train-ranker catboost
setup: .venv/bin/python
	.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
	.venv/bin/python scripts/prepare.py "$(ARCHIVE)"

.venv/bin/python:
	$(PYTHON) -m venv .venv

baseline:
	.venv/bin/python -m recsys

evaluate:
	.venv/bin/python -m recsys.evaluate

compare:
	.venv/bin/python -m recsys.evaluate --compare

views:
	.venv/bin/python -m recsys --views

compare-peers:
	.venv/bin/python -m recsys.evaluate --policies views peer-views peer-messages

peer-views peer-messages five-anchors catboost:
	.venv/bin/python -m recsys --policy $@

graph:
	.venv/bin/python -m recsys.item_graph

item-stats:
	.venv/bin/python -m recsys.item_stats

pointwise-data:
	.venv/bin/python -m recsys.pointwise --start-hour $(START_HOUR) --end-hour $(END_HOUR)

TRAIN_HOURS ?= 10
train-ranker:
	.venv/bin/python -m recsys.train_ranker --hours $(TRAIN_HOURS)
