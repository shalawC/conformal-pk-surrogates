# Reproduce everything:  make all
# On Windows without make:  python run_all.py
PY ?= python -W ignore
SIM ?= slow
REPS ?= 100

.PHONY: all test data models timing experiments analysis quick clean

all: test data models timing experiments analysis

test:
	$(PY) -m pytest -q tests

data:
	$(PY) -m src.data

models:
	$(PY) -m src.models --sim $(SIM)

timing:
	$(PY) -m src.timing --sim $(SIM)

experiments:
	$(PY) -m src.experiments --sim $(SIM) --reps $(REPS)

oracle_check:
	$(PY) -m src.oracle_check --sim $(SIM)

analysis: oracle_check
	$(PY) -m src.analysis --sim $(SIM)
	$(PY) -m src.revision --sim $(SIM) --reps $(REPS)
	$(PY) -m src.replicates --sim $(SIM) --k 5 --reps 20
	$(PY) -m src.revision_analysis --sim $(SIM)

quick:
	$(PY) run_all.py --quick

clean:
	rm -rf data artifacts results

# local-only extra targets (not in the public repository)
-include paper.mk
