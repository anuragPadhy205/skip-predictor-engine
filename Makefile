# Full pipeline. Override scale:  make all SCALE=medium
SCALE   ?= small
EPOCHS  ?= 8
PY      ?= python3

.PHONY: all setup data features baselines train eval serve clean reset

all: data features baselines train eval
	@echo ""
	@echo "Done. Read reports/eval.md, then:  make serve"

setup:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.simulate --scale $(SCALE)

features:
	$(PY) -m src.features

baselines:
	$(PY) -m src.baselines

train:
	$(PY) -m src.train --epochs $(EPOCHS)

eval:
	$(PY) -m src.evaluate

serve:
	$(PY) -m src.serve --demo

clean:
	rm -rf src/__pycache__ reports/*.png

reset: clean
	rm -f data/*.parquet data/*.duckdb artifacts/*.pt artifacts/*.json
