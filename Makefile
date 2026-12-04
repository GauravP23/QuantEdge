PYTHON ?= python3
ROWS ?= 100000
SEED ?= 42

.PHONY: help setup data model build test bench report all dashboard clean

help:
	@echo "make setup    - install ONNX Runtime C++"
	@echo "make data     - generate synthetic LOB data"
	@echo "make model    - train + export FP32/INT8 ONNX models"
	@echo "make build    - build C++ replay engine and tests"
	@echo "make test     - run C++ and Python tests"
	@echo "make bench    - run C++/Python benchmarks and report"
	@echo "make all      - complete pipeline (scripts/run_all.sh)"
	@echo "make dashboard- optional Streamlit dashboard"

setup:
	bash scripts/setup_onnxruntime.sh

data:
	$(PYTHON) -m quantedge generate --rows $(ROWS) --seed $(SEED)

model:
	$(PYTHON) -m quantedge train

build: setup
	bash scripts/build.sh

test: build
	ctest --test-dir build --output-on-failure
	$(PYTHON) -m pytest

bench: build
	$(PYTHON) -m quantedge pipeline --rows $(ROWS) --seed $(SEED)

report:
	$(PYTHON) -m quantedge report

all:
	bash scripts/run_all.sh

dashboard:
	$(PYTHON) -m streamlit run dashboard/streamlit_app.py

clean:
	rm -rf build data/*.csv models/*.onnx models/metadata.json \
		results/*.json results/*.csv reports/*.html reports/*.md \
		.pytest_cache
