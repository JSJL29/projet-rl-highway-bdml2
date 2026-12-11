"""Entraînement (un run = config x algorithme x graine) et orchestration parallèle des expériences."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .configs import ENV_ID, N_ENVS, algo_kwargs, make_config

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
TB_DIR = ROOT / "highway"  # dossier lu par %tensorboard dans le notebook

N_EVAL_EPISODES = 50
VAL_SEED0 = 20_000  # graines de validation (sélection du modèle final), distinctes du test (10 000+)


@dataclass(frozen=True)
class Run:
    experiment: str          # "obs" (observations) ou "act" (actions)
    obs: str
    action: str
    algo: str
    seed: int
    timesteps: int
    policy_frequency: int = 1
    overrides: tuple = ()    # hyperparamètres modifiés, ex. (("gamma", 0.95),)

    @property
    def name(self) -> str:
        suffix = "".join(f"-{k}{v}" for k, v in self.overrides)
        if self.experiment == "final":  # candidats du modèle final : budgets différents
            suffix += f"-{self.policy_frequency}Hz-{self.timesteps // 1000}k"
        return f"{self.obs}-{self.action}-{self.algo}{suffix}-s{self.seed}"

    @property
    def config(self) -> dict:
        return make_config(self.obs, self.action, self.policy_frequency)

    @property
    def model_path(self) -> Path:
        return MODELS_DIR / self.experiment / f"{self.name}.zip"

    @property
    def log_path(self) -> Path:
        return RESULTS_DIR / self.experiment / f"{self.name}_train.csv"

    @property
    def eval_path(self) -> Path:
        return RESULTS_DIR / self.experiment / f"{self.name}_eval.csv"

    @property
    def val_path(self) -> Path:
        return RESULTS_DIR / self.experiment / f"{self.name}_val.csv"

    @property
    def meta_path(self) -> Path:
        return RESULTS_DIR / self.experiment / f"{self.name}_meta.json"

    def done(self) -> bool:
        return self.model_path.exists() and self.eval_path.exists() and self.meta_path.exists()


def algo_class(algo: str):
    from stable_baselines3 import DQN, PPO, SAC
    return {"DQN": DQN, "PPO": PPO, "SAC": SAC}[algo]


def train_run(run: Run, tensorboard: bool = True) -> dict:
    """Entraîne un agent, le sauvegarde et l'évalue sur les épisodes d'évaluation communs."""
    import torch
    import highway_env  # noqa: F401
    from stable_baselines3.common.env_util import make_vec_env

    from .callbacks import EpisodeLogger
    from .evaluation import run_episodes, summarize

    torch.set_num_threads(1)  # 1 cœur par run : les runs sont parallélisés entre eux
    for p in (run.model_path, run.log_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    env = make_vec_env(ENV_ID, n_envs=N_ENVS[run.algo], seed=run.seed,
                       env_kwargs={"config": run.config})
    kwargs = algo_kwargs(run.algo, run.obs, run.policy_frequency, run.timesteps)
    kwargs.update(dict(run.overrides))
    policy = kwargs.pop("policy")
    model = algo_class(run.algo)(
        policy, env, seed=run.seed, verbose=0, device="cpu",
        tensorboard_log=str(TB_DIR / run.experiment) if tensorboard else None, **kwargs)
    logger = EpisodeLogger(run.policy_frequency)
    t0 = time.perf_counter()
    model.learn(total_timesteps=run.timesteps, callback=logger, tb_log_name=run.name)
    train_time = time.perf_counter() - t0
    model.save(run.model_path)
    env.close()

    pd.DataFrame(logger.rows).to_csv(run.log_path, index=False)
    ev = run_episodes(model, run.config, n_episodes=N_EVAL_EPISODES)
    ev.to_csv(run.eval_path, index=False)
    meta = dict(asdict(run), name=run.name, train_time=train_time, **summarize(ev))
    if run.experiment == "final":
        # Épisodes de validation (autres graines que le test) : servent à choisir le modèle final.
        val = run_episodes(model, run.config, n_episodes=N_EVAL_EPISODES, seed0=VAL_SEED0)
        val.to_csv(run.val_path, index=False)
        meta.update({f"val_{k}": v for k, v in summarize(val).items()})
    run.meta_path.write_text(json.dumps(meta, indent=2, default=float))
    return meta


def estimated_minutes(run: Run) -> float:
    """Durée approximative d'un run (débits mesurés sur un CPU ARM 4 cœurs)."""
    speed = {"DQN": 26, "PPO": 18, "SAC": 12}[run.algo] * (2.5 if run.policy_frequency > 1 else 1)
    if run.obs == "Grayscale":
        speed /= 3
    return run.timesteps / speed / 60


def _worker(run: Run) -> dict:
    try:
        return train_run(run)
    except Exception as e:  # un run qui échoue ne doit pas bloquer les autres
        return dict(name=run.name, error=repr(e))


def run_all(runs: list[Run], n_workers: int | None = None, retrain: bool = False) -> None:
    """Lance en parallèle les runs manquants (ou tous si ``retrain``)."""
    todo = [r for r in runs if retrain or not r.done()]
    print(f"{len(runs) - len(todo)} runs déjà présents, {len(todo)} à entraîner.")
    if not todo:
        return
    n_workers = n_workers or max(1, min(len(todo), os.cpu_count() or 1))
    # Les runs les plus longs d'abord pour mieux remplir les workers.
    todo.sort(key=lambda r: -estimated_minutes(r))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(n_workers) as pool:
        futures = {pool.submit(_worker, r): r for r in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            elapsed = (time.perf_counter() - t0) / 60
            if "error" in res:
                print(f"[{k}/{len(todo)}] {res['name']} ÉCHEC : {res['error']}")
            else:
                print(f"[{k}/{len(todo)}] {res['name']:<40} collisions={res['collision_rate']:.0%} "
                      f"vitesse={res['mean_speed']:.1f} m/s  ({res['train_time'] / 60:.1f} min, total {elapsed:.0f} min)",
                      flush=True)


def load_model(run: Run):
    return algo_class(run.algo).load(run.model_path, device="cpu")


def combo_name(r: Run) -> str:
    name = f"{r.obs} / {r.action} / {r.algo}"
    if r.experiment == "act" or (r.experiment == "final" and r.policy_frequency != 1):
        name += f" @{r.policy_frequency}Hz"
    if r.experiment == "final":
        name += f" {r.timesteps // 1000}k"
    if r.overrides:
        name += " (" + ", ".join(f"{k}={v}" for k, v in r.overrides) + ")"
    return name


def load_results(runs: list[Run]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Renvoie (méta par run, logs d'entraînement concaténés, épisodes d'évaluation concaténés)."""
    metas, logs, evals = [], [], []
    for r in runs:
        if not r.done():
            continue
        meta = json.loads(r.meta_path.read_text())
        meta["combo"] = combo_name(r)
        metas.append(meta)
        tag = dict(obs=r.obs, action=r.action, algo=r.algo, seed=r.seed, combo=combo_name(r))
        if r.log_path.exists():
            logs.append(pd.read_csv(r.log_path).assign(**tag))
        evals.append(pd.read_csv(r.eval_path).assign(**tag))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    meta_df = pd.DataFrame(metas)
    return meta_df, cat(logs), cat(evals)
