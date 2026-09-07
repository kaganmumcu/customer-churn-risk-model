.PHONY: setup run notebook test all

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt

run:
	MPLBACKEND=Agg MPLCONFIGDIR=.mplconfig .venv/bin/python -m src.pipeline

notebook: run
	.venv/bin/python scripts/build_notebook.py
	MPLBACKEND=Agg MPLCONFIGDIR=.mplconfig .venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/customer_churn_risk_model.ipynb --ExecutePreprocessor.timeout=300

test:
	.venv/bin/python -m unittest discover -s tests -v

all: notebook test
