#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=2
PY="${PYTHON:-python}"
for seed in 0 1 2; do
  "$PY" src/diffusion.py --seed "$seed" --epochs 40
done
"$PY" src/run_experiments.py --instances 30 --secondary 12 --workers 2
"$PY" src/run_chain.py --instances 10
"$PY" -m unittest tests/test_contract.py -v
"$PY" src/analyze.py
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
