"""Évaluation équitable : mêmes épisodes (graines de reset fixées) pour tous les agents."""
from __future__ import annotations

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np
import pandas as pd

from .configs import ENV_ID

EVAL_SEED0 = 10_000  # graines de reset réservées à l'évaluation (jamais vues en entraînement)


def run_episodes(model, config: dict | None, n_episodes: int = 50, seed0: int = EVAL_SEED0,
                 deterministic: bool = True) -> pd.DataFrame:
    """Joue ``n_episodes`` épisodes (reset(seed=seed0+i)) et renvoie une ligne par épisode.

    Métriques comparables quelle que soit la config :
      - ``crashed``      : collision pendant l'épisode ;
      - ``seconds``      : temps de conduite simulé (pas / policy_frequency) ;
      - ``mean_speed``   : vitesse moyenne (m/s) ;
      - ``distance``     : distance parcourue (m) ;
      - ``return_1hz``   : retour divisé par policy_frequency = somme des récompenses
                           pondérée par la durée d'un pas (en secondes). Max 30 dans toutes
                           les configs, contrairement au retour brut (max 30 x policy_frequency).
    """
    env = gym.make(ENV_ID, config=config)
    pf = env.unwrapped.config["policy_frequency"]
    rows = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        done = False
        ret, steps, speeds, crashed = 0.0, 0, [], False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            ret += float(r)
            steps += 1
            speeds.append(float(info["speed"]))
            crashed = crashed or bool(info["crashed"])
            done = terminated or truncated
        rows.append(dict(episode=i, ep_return=ret, steps=steps, seconds=steps / pf,
                         crashed=crashed, mean_speed=float(np.mean(speeds)),
                         distance=float(np.sum(speeds) / pf), return_1hz=ret / pf))
    env.close()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    return dict(
        collision_rate=df.crashed.mean(),
        seconds=df.seconds.mean(),
        mean_speed=df.mean_speed.mean(),
        distance=df.distance.mean(),
        ep_return=df.ep_return.mean(),
        return_1hz=df.return_1hz.mean(),
    )
