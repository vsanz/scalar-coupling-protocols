PYTHON ?= python3

.PHONY: all figures validate check clean

all: figures validate

figures:
	$(PYTHON) simulate_revision.py

validate:
	$(PYTHON) validate_convergence.py

check:
	$(PYTHON) -m py_compile simulate_revision.py validate_convergence.py
	$(PYTHON) validate_convergence.py

clean:
	rm -rf __pycache__
