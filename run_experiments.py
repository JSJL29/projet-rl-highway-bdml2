"""Entraîne tous les agents du projet (reprend là où il s'est arrêté).

    python run_experiments.py                 # tout : expériences 1, 2, 3 et modèle final
    python run_experiments.py --only obs hp   # seulement certains groupes (obs, act, hp, final)
    python run_experiments.py --workers 2
    python run_experiments.py --retrain       # réentraîne même si les modèles existent
"""
import argparse

from highway_rl.experiments import act_runs, final_candidates, hp_runs, obs_runs
from highway_rl.training import run_all

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", choices=["obs", "act", "hp", "final"], default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--retrain", action="store_true")
    a = p.parse_args()
    groups = {"obs": obs_runs, "act": act_runs, "hp": hp_runs, "final": final_candidates}
    runs = [r for k, f in groups.items() if a.only is None or k in a.only for r in f()]
    run_all(runs, n_workers=a.workers, retrain=a.retrain)
