#!/usr/bin/env bash
# Запись HARE dev: сначала падения и «вниз», потом остальное. Повтор пропускает готовое.
set -e
PY=.venv/Scripts/python
$PY training/fall/trace_v5.py --role dev --source hare --cls Fall,NGD,SIT
$PY training/fall/trace_v5.py --role dev --source hare
