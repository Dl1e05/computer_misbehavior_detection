#!/usr/bin/env bash
# Запись dev и train без HARE. Повтор пропускает готовое.
set -e
PY=.venv/Scripts/python
$PY training/fall/trace_v5.py --role dev --source le2i,urfall,gmdcsa24
$PY training/fall/trace_v5.py --role train
$PY training/fall/trace_v5.py --role dev --source meva
