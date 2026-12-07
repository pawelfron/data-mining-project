SEJM_TERM ?= 9
WORKERS   ?= 8
MAX_DAYS  ?=
TEXT      ?= Musimy obniżyć podatki dla przedsiębiorców i ograniczyć biurokrację.
TERMS     ?= 9,10

.DEFAULT_GOAL := help
.PHONY: setup fetch fetch10 prepare-term prepare-combined train train-side train-club predict predict-club notebook clean clean-all all

setup:
	uv sync

fetch:
	uv run fetch-representatives --term $(SEJM_TERM)
	uv run fetch-speeches --term $(SEJM_TERM) --workers $(WORKERS) $(if $(MAX_DAYS),--max-days $(MAX_DAYS),)

fetch10:
	uv run fetch-representatives --term 10
	uv run fetch-speeches --term 10 --workers $(WORKERS) $(if $(MAX_DAYS),--max-days $(MAX_DAYS),)

prepare-term:
	uv run merge-speeches --term $(SEJM_TERM)
	uv run clean-speeches --input data/term$(SEJM_TERM)/dataset.csv --output data/term$(SEJM_TERM)/dataset_clean.csv
	uv run label-sides --input data/term$(SEJM_TERM)/dataset_clean.csv --output data/term$(SEJM_TERM)/dataset_labeled.csv

prepare-combined:
	uv run combine-datasets --terms $(TERMS) --output data/combined/dataset_labeled.csv
	uv run split-dataset --input data/combined/dataset_labeled.csv --output-dir data/combined/splits

train:
	uv run train-baseline --splits-dir data/combined/splits --output-dir models

train-side:
	uv run train-side --splits-dir data/term9/splits --output-dir models/side

train-club:
	uv run train-club --splits-dir data/term9/splits --output-dir models/club

predict:
	uv run predict-side "$(TEXT)"

predict-club:
	uv run predict-club "$(TEXT)"

notebook:
	uv run jupyter notebook src/data_mining_project/notebooks/presentation.ipynb

clean:
	rm -rf models data/term$(SEJM_TERM)/splits data/combined
	rm -f data/term$(SEJM_TERM)/dataset.csv data/term$(SEJM_TERM)/dataset_clean.csv data/term$(SEJM_TERM)/dataset_labeled.csv

clean-all:
	rm -rf data models

all: setup fetch10 prepare-term
	$(MAKE) prepare-term SEJM_TERM=9
	$(MAKE) prepare-combined
	$(MAKE) train
