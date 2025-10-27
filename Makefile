.ONESHELL:
PY?=python

setup:
	$(PY) -m pip install -r requirements.txt

preprocess:
	$(PY) -m src.cli preprocess --config configs/preprocess.yaml

train-gen:
	$(PY) -m src.cli train --stage gen --config configs/gen.yaml

train-predictor:
	$(PY) -m src.cli train --stage predictor --config configs/predictor.yaml

train-rl:
	$(PY) -m src.cli train --stage rl --config configs/rl.yaml

backtest:
	$(PY) -m src.cli backtest --scenarios all --seed 42

report:
	$(PY) -m src.cli report --out report/

all: preprocess train-gen train-predictor train-rl backtest report
