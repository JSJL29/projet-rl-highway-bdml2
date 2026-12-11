<img src="assets/icon.svg" width="64" height="64" alt="">

# Projet final RL (BDML2) : conduite sur autoroute avec highway-env

Agents Stable-Baselines3 (DQN, PPO, SAC) entraînés sur `highway-fast-v0`, avec comparaison de
4 types d'observations et de 3 types d'actions.

## Contenu

| Chemin | Rôle |
|---|---|
| `Final Project (BDML2).ipynb` | notebook complet (s'exécute d'un seul coup) |
| `highway_rl/` | code : configs d'env et hyperparamètres, entraînement parallèle, évaluation, figures |
| `run_experiments.py` | relance les entraînements en ligne de commande (reprise automatique) |
| `models/` | poids de tous les agents (`obs/`, `act/`, `hp/`, `final/`) ; `highway_final.zip` = modèle final |
| `results/` | logs d'entraînement par épisode, épisodes d'évaluation, métadonnées par run |
| `figures/` | figures du notebook (pour le rapport) |
| `tools/build_notebook.py` | génère le notebook à partir du notebook fourni |

## Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook "Final Project (BDML2).ipynb"
```

Par défaut (`RETRAIN = False`), le notebook réutilise les modèles de `models/` et n'entraîne que
les runs manquants (quelques minutes). Pour tout réentraîner : `RETRAIN = True` dans le notebook, ou
`python run_experiments.py --retrain` (~5 h sur 4 cœurs CPU).
