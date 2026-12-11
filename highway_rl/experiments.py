"""Plan d'expériences.

Expérience 1 (« obs ») : on fait varier l'observation, action fixée (DiscreteMetaAction, 1 Hz).
    4 observations x {DQN, PPO} x 3 graines, 20 000 pas chacun (= 20 000 s de conduite simulée).
Expérience 2 (« act ») : observation fixée (Kinematics), on fait varier l'action à 5 Hz.
    DiscreteMeta {DQN, PPO}, Discrete {DQN, PPO}, Continuous {PPO, SAC} x 3 graines,
    100 000 pas chacun (= 20 000 s de conduite simulée, même budget en temps que l'expérience 1).
Modèle final : la meilleure combinaison, réentraînée plus longtemps.
"""
from __future__ import annotations

from .training import Run

SEEDS = [0, 1, 2]
OBS_TIMESTEPS = 20_000
ACT_PF = 5
ACT_TIMESTEPS = 20_000 * ACT_PF

OBS_LIST = ["Kinematics", "OccupancyGrid", "TimeToCollision", "Grayscale"]
OBS_ALGOS = ["DQN", "PPO"]

ACT_COMBOS = [("DiscreteMeta", "DQN"), ("DiscreteMeta", "PPO"),
              ("Discrete", "DQN"), ("Discrete", "PPO"),
              ("Continuous", "PPO"), ("Continuous", "SAC")]


def obs_runs() -> list[Run]:
    return [Run("obs", o, "DiscreteMeta", a, s, OBS_TIMESTEPS, 1)
            for o in OBS_LIST for a in OBS_ALGOS for s in SEEDS]


def act_runs() -> list[Run]:
    return [Run("act", "Kinematics", act, a, s, ACT_TIMESTEPS, ACT_PF)
            for act, a in ACT_COMBOS for s in SEEDS]


# Étude d'hyperparamètres (expérience 3, « hp ») sur la combinaison de référence
# Kinematics / DiscreteMeta / DQN à 1 Hz ; la référence (gamma=0.8, lr=5e-4) vient de l'expérience 1.
HP_VARIANTS = [(("gamma", 0.6),), (("gamma", 0.95),), (("learning_rate", 1e-4),), (("learning_rate", 2e-3),)]


def hp_runs() -> list[Run]:
    return [Run("hp", "Kinematics", "DiscreteMeta", "DQN", s, OBS_TIMESTEPS, 1, ov)
            for ov in HP_VARIANTS for s in SEEDS]


# Modèle final. 1er candidat : la meilleure combinaison des expériences 1-2 (meilleur retour normalisé
# moyen sur 3 graines, TimeToCollision / DiscreteMeta / DQN) avec un budget doublé. Il ne fait pas mieux
# que la moyenne de l'expérience 1 (32 % de collisions) : on ajoute des candidats plus longs, inspirés des
# expériences 2 et 3, et on choisit celui qui a le meilleur retour sur des épisodes de VALIDATION
# (graines 20 000+), le test (graines 10 000+) restant réservé au rapport.
def final_candidates() -> list[Run]:
    return [
        Run("final", "TimeToCollision", "DiscreteMeta", "DQN", 0, 40_000, 1),
        Run("final", "TimeToCollision", "DiscreteMeta", "DQN", 0, 100_000, 1),
        Run("final", "TimeToCollision", "DiscreteMeta", "DQN", 0, 100_000, 1, (("learning_rate", 2e-3),)),
        Run("final", "Kinematics", "Discrete", "PPO", 0, 300_000, 5),
    ]


def final_run() -> Run:
    """Candidat ayant le meilleur retour normalisé sur les épisodes de validation."""
    import json
    cands = [r for r in final_candidates() if r.done()]
    if not cands:
        return final_candidates()[0]
    score = lambda r: json.loads(r.meta_path.read_text()).get("val_return_1hz", -1)
    return max(cands, key=score)
