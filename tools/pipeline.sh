#!/usr/bin/env bash
# Pipeline complet (reprend là où il s'est arrêté : les runs déjà terminés sont sautés) :
#   1. expériences 1 (obs) et 2 (act)
#   2. expérience 3 (hp) + modèle final (meilleure combinaison des expériences 1-2)
#   3. génération et exécution du notebook
# Lancé en service systemd utilisateur pour survivre à la fermeture de la session :
#   systemd-run --user --unit=highway-rl --working-directory="$PWD" bash tools/pipeline.sh
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs
log() { echo "$(date '+%F %T') $*" >> logs/pipeline.log; }

log "début"
python -W ignore run_experiments.py --only obs act --workers 4 >> logs/experiments.log 2>&1
log "expériences 1-2 terminées"
python -W ignore run_experiments.py --only obs act hp final --workers 4 >> logs/hp_final.log 2>&1
log "expérience 3 + modèle final terminés"
python tools/build_notebook.py tools/original_notebook.ipynb "Final Project (BDML2).ipynb" >> logs/pipeline.log 2>&1
jupyter nbconvert --to notebook --execute --inplace "Final Project (BDML2).ipynb" --ExecutePreprocessor.timeout=-1 >> logs/pipeline.log 2>&1
log "notebook exécuté (code $?)"
