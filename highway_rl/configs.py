"""Configurations d'environnement (observations x actions) et hyperparamètres des algorithmes.

Toutes les configs partent de la config par défaut de ``highway-fast-v0`` (récompense,
densité de trafic, durée de 30 s...) : seules l'observation, l'action et la fréquence de
décision changent, afin que les comparaisons portent uniquement sur ces choix.
"""
from __future__ import annotations

import copy

import numpy as np

ENV_ID = "highway-fast-v0"

# --------------------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------------------
OBSERVATIONS: dict[str, dict] = {
    # Table V x F des véhicules proches (défaut de highway-env) : 5 véhicules x
    # [presence, x, y, vx, vy], coordonnées relatives à l'ego et normalisées.
    "Kinematics": {
        "type": "Kinematics",
        "vehicles_count": 5,
        "features": ["presence", "x", "y", "vx", "vy"],
        "absolute": False,
        "normalize": True,
    },
    # Grille égocentrée 11 x 11 (cases de 5 m sur +-27.5 m) : présence des véhicules,
    # vitesses relatives et zone carrossable.
    "OccupancyGrid": {
        "type": "OccupancyGrid",
        "vehicles_count": 15,
        "features": ["presence", "vx", "vy", "on_road"],
        "grid_size": [[-27.5, 27.5], [-27.5, 27.5]],
        "grid_step": [5, 5],
        "absolute": False,
    },
    # Temps avant collision prédit sur 3 voies x 3 vitesses x 10 pas d'horizon (1 s).
    "TimeToCollision": {
        "type": "TimeToCollision",
        "horizon": 10,
    },
    # Images : 4 frames 128 x 64 en niveaux de gris empilées (pour un CNN).
    "Grayscale": {
        "type": "GrayscaleObservation",
        "observation_shape": (128, 64),
        "stack_size": 4,
        "weights": [0.2989, 0.5870, 0.1140],
        "scaling": 1.75,
    },
}

# --------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------
# Plages communes aux actions continues et discrétisées pour que la comparaison soit juste.
ACC_RANGE = [-5.0, 5.0]          # m/s^2
STEER_RANGE = [-np.pi / 18, np.pi / 18]  # +-10 degrés : suffisant pour changer de voie

ACTIONS: dict[str, dict] = {
    # 5 manoeuvres de haut niveau (LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER) exécutées
    # par des contrôleurs bas niveau.
    "DiscreteMeta": {"type": "DiscreteMetaAction"},
    # Accélération et braquage continus.
    "Continuous": {
        "type": "ContinuousAction",
        "acceleration_range": ACC_RANGE,
        "steering_range": STEER_RANGE,
    },
    # Même espace que Continuous, discrétisé en 3 valeurs par axe -> 9 actions.
    "Discrete": {
        "type": "DiscreteAction",
        "acceleration_range": ACC_RANGE,
        "steering_range": STEER_RANGE,
        "actions_per_axis": 3,
    },
}


def make_config(obs: str = "Kinematics", action: str = "DiscreteMeta", policy_frequency: int = 1) -> dict:
    """Construit le dict ``config`` passé à ``gym.make(ENV_ID, config=...)``.

    ``offroad_terminal`` termine l'épisode si la voiture quitte la route : sans effet pour
    les méta-actions (qui ne peuvent pas sortir de la route) mais indispensable en
    contrôle bas niveau pour ne pas gaspiller des épisodes entiers hors piste.
    """
    return {
        "observation": copy.deepcopy(OBSERVATIONS[obs]),
        "action": copy.deepcopy(ACTIONS[action]),
        "policy_frequency": policy_frequency,
        "offroad_terminal": True,
    }


# --------------------------------------------------------------------------------------
# Hyperparamètres
# --------------------------------------------------------------------------------------
def gamma_for(policy_frequency: int, gamma_1hz: float = 0.8) -> float:
    """Garde le même horizon *en secondes* quelle que soit la fréquence de décision.

    gamma = 0.8 à 1 Hz (valeur recommandée par highway-env) <=> 0.8**(1/5) ~ 0.956 à 5 Hz.
    """
    return float(gamma_1hz ** (1.0 / policy_frequency))


def algo_kwargs(algo: str, obs: str, policy_frequency: int, total_timesteps: int) -> dict:
    """Hyperparamètres SB3 (inspirés des scripts officiels de highway-env)."""
    f = policy_frequency
    gamma = gamma_for(f)
    cnn = obs == "Grayscale"
    policy = "CnnPolicy" if cnn else "MlpPolicy"
    if algo == "DQN":
        kw = dict(
            policy=policy,
            learning_rate=5e-4,
            buffer_size=15_000 * f,
            learning_starts=200 * f,
            batch_size=32,
            gamma=gamma,
            train_freq=1,
            gradient_steps=1,
            target_update_interval=50 * f,
            exploration_fraction=0.7,
            exploration_final_eps=0.05,
        )
        if not cnn:
            kw["policy_kwargs"] = dict(net_arch=[256, 256])
        return kw
    if algo == "PPO":
        kw = dict(
            policy=policy,
            learning_rate=5e-4,
            n_steps=128 * f,          # x4 envs -> 512 transitions / rollout à 1 Hz
            batch_size=64,
            n_epochs=10,
            gamma=gamma,
            gae_lambda=0.95,
            ent_coef=0.0,
            clip_range=0.2,
        )
        if not cnn:
            kw["policy_kwargs"] = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
        return kw
    if algo == "SAC":
        return dict(
            policy=policy,
            learning_rate=3e-4,
            buffer_size=100_000,
            learning_starts=1_000,
            batch_size=256,
            gamma=gamma,
            tau=0.005,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=dict(net_arch=[256, 256]),
        )
    raise ValueError(algo)


# Nombre d'environnements parallèles (vectorisés) par algorithme.
N_ENVS = {"DQN": 1, "SAC": 1, "PPO": 4}
