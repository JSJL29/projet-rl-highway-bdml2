"""Figures : courbes d'apprentissage (moyenne +- écart-type sur les graines) et barres d'évaluation."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

METRIC_LABELS = {
    "crashed": "Taux de collision",
    "ep_seconds": "Durée de l'épisode (s)",
    "mean_speed": "Vitesse moyenne (m/s)",
    "return_1hz": "Retour normalisé en temps",
}


def _smoothed(df: pd.DataFrame, x: str, metric: str, grid: np.ndarray, window: int) -> np.ndarray:
    df = df.sort_values(x)
    y = df[metric].astype(float).rolling(window, min_periods=max(1, window // 4)).mean().to_numpy()
    xs = df[x].to_numpy(dtype=float)
    out = np.interp(grid, xs, y, left=np.nan, right=np.nan)
    return out


def learning_curves(logs: pd.DataFrame, x: str = "timesteps", metrics=("crashed", "ep_seconds", "mean_speed", "return_1hz"),
                    window: int = 100, n_points: int = 60, title: str = "", save: str | None = None):
    """Une figure par métrique ; une courbe par combinaison (moyenne des graines, bande = +-1 écart-type)."""
    logs = logs.copy()
    if "return_1hz" in metrics and "return_1hz" not in logs:
        pf = logs.ep_steps / logs.ep_seconds
        logs["return_1hz"] = logs.ep_return / pf
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 3.6))
    grid = np.linspace(0, logs[x].max(), n_points)
    for combo, g in logs.groupby("combo", sort=False):
        for ax, m in zip(axes, metrics):
            curves = np.array([_smoothed(gs, x, m, grid, window) for _, gs in g.groupby("seed")])
            with np.errstate(all="ignore"):
                mu, sd = np.nanmean(curves, 0), np.nanstd(curves, 0)
            line, = ax.plot(grid, mu, label=combo)
            ax.fill_between(grid, mu - sd, mu + sd, alpha=0.18, color=line.get_color())
    for ax, m in zip(axes, metrics):
        ax.set_title(METRIC_LABELS.get(m, m))
        ax.set_xlabel("Pas d'environnement" if x == "timesteps" else "Temps réel d'entraînement (s)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches="tight")
    plt.show()


def summary_table(meta: pd.DataFrame) -> pd.DataFrame:
    """Moyenne +- écart-type sur les graines des métriques d'évaluation (50 épisodes communs)."""
    cols = ["collision_rate", "seconds", "mean_speed", "distance", "return_1hz", "train_time"]
    agg = meta.groupby("combo", sort=False)[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    fmt = {"collision_rate": "{:.0%}", "train_time": "{:.0f}"}
    for c in cols:
        f = fmt.get(c, "{:.2f}")
        out[c] = [f"{f.format(m)} ± {f.format(s)}" for m, s in zip(agg[(c, "mean")], agg[(c, "std")])]
    out = out.rename(columns={"collision_rate": "collisions", "seconds": "durée (s)", "mean_speed": "vitesse (m/s)",
                              "distance": "distance (m)", "return_1hz": "retour normalisé",
                              "train_time": "temps d'entraînement (s)"})
    return out


def eval_bars(meta: pd.DataFrame, title: str = "", save: str | None = None):
    cols = [("collision_rate", "Taux de collision"), ("seconds", "Durée sans crash (s)"),
            ("mean_speed", "Vitesse moyenne (m/s)"), ("return_1hz", "Retour normalisé")]
    agg = meta.groupby("combo", sort=False)
    fig, axes = plt.subplots(1, len(cols), figsize=(4.6 * len(cols), 0.45 * agg.ngroups + 1.6), sharey=True)
    names = list(agg.groups.keys())
    y = np.arange(len(names))
    for ax, (c, label) in zip(axes, cols):
        mu, sd = agg[c].mean().reindex(names), agg[c].std().reindex(names)
        ax.barh(y, mu, xerr=sd, color=plt.cm.tab10(np.arange(len(names)) % 10), alpha=0.85, capsize=3)
        for s_idx, (combo, g) in enumerate(agg):
            ax.scatter(g[c], np.full(len(g), names.index(combo)), color="k", s=10, zorder=3)
        ax.set_title(label)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(title)
    fig.tight_layout()
    if save:
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches="tight")
    plt.show()
