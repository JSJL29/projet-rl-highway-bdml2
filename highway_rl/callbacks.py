"""Callback SB3 qui enregistre chaque épisode d'entraînement (pas, temps réel, métriques)."""
from __future__ import annotations

import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeLogger(BaseCallback):
    """Journalise, pour chaque épisode terminé pendant l'entraînement :
    pas d'environnement cumulés, temps réel écoulé, retour, durée (s), crash, vitesse moyenne.
    """

    def __init__(self, policy_frequency: int, verbose: int = 0):
        super().__init__(verbose)
        self.pf = policy_frequency
        self.rows: list[dict] = []

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self.t0 = time.perf_counter()
        self.ep_ret = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=int)
        self.ep_speed = np.zeros(n)

    def _on_step(self) -> bool:
        rewards = self.locals["rewards"]
        dones = self.locals["dones"]
        infos = self.locals["infos"]
        self.ep_ret += rewards
        self.ep_len += 1
        for i, info in enumerate(infos):
            self.ep_speed[i] += float(info.get("speed", 0.0))
            if dones[i]:
                self.rows.append(
                    dict(
                        timesteps=self.num_timesteps,
                        wall_time=time.perf_counter() - self.t0,
                        ep_return=float(self.ep_ret[i]),
                        ep_steps=int(self.ep_len[i]),
                        ep_seconds=self.ep_len[i] / self.pf,
                        crashed=bool(info.get("crashed", False)),
                        mean_speed=self.ep_speed[i] / self.ep_len[i],
                    )
                )
                self.ep_ret[i] = 0.0
                self.ep_len[i] = 0
                self.ep_speed[i] = 0.0
        return True
