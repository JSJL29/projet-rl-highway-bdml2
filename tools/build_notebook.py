"""Construit le notebook final à partir du notebook fourni (les cellules « Do not modify » sont
conservées telles quelles ; seules les cellules « YOUR CODE HERE » sont remplies et des
cellules d'analyse sont insérées).

    python tools/build_notebook.py <notebook_fourni.ipynb> "Final Project (BDML2).ipynb"
"""
import sys
import uuid

import nbformat

src, dst = sys.argv[1], sys.argv[2]
nb = nbformat.read(src, as_version=4)
cells = nb.cells


def md(text):
    c = nbformat.v4.new_markdown_cell(text.strip("\n"))
    c.id = uuid.uuid4().hex[:12]
    return c


def code(text):
    c = nbformat.v4.new_code_cell(text.strip("\n"))
    c.id = uuid.uuid4().hex[:12]
    return c


def set_code(cell, text):
    cell.source = text.strip("\n")
    cell.outputs = []
    cell.execution_count = None


# Repérage des cellules du notebook fourni par leur contenu.
def find(pred, start=0):
    for i in range(start, len(cells)):
        if pred(cells[i]):
            return i
    raise KeyError


for c in cells:
    if c.cell_type == "code":
        c.outputs = []
        c.execution_count = None
    c.metadata.pop("executionInfo", None)
    c.metadata.pop("colab", None)  # contient une capture de TensorBoard de 8 Mo
    c.metadata.pop("outputId", None)

i_action = find(lambda c: "Look at the action space" in c.source) + 1
i_obs = find(lambda c: "Look at the observation space" in c.source) + 1
i_train = find(lambda c: c.source.strip().startswith("######### YOUR CODE HERE") , i_obs + 1)
i_fancy = find(lambda c: "SOME OTHER FANCY TRAINING" in c.source)
i_save = find(lambda c: "SAVE YOUR FINAL MODEL" in c.source)
i_bonus = find(lambda c: c.source.startswith("# 🎁 Bonus"))

# --------------------------------------------------------------------------------------
# Espaces d'actions et d'observations
# --------------------------------------------------------------------------------------
set_code(cells[i_action], r'''
######### YOUR CODE HERE #########
import itertools
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath("."))  # package local highway_rl/ (code du projet)
from highway_rl.configs import ACTIONS, OBSERVATIONS, make_config

env_explore = gym.make("highway-fast-v0")
print("Espace d'actions par défaut :", env_explore.action_space)
print("Méta-actions (DiscreteMetaAction) :", env_explore.unwrapped.action_type.actions)
print("Vitesses cibles accessibles via FASTER/SLOWER :", env_explore.unwrapped.action_type.target_speeds, "m/s")

# Les deux autres types d'actions étudiés (mêmes plages d'accélération et de braquage)
for act in ["Continuous", "Discrete"]:
    e = gym.make("highway-fast-v0", config=make_config("Kinematics", act, policy_frequency=5))
    print(f"{act:<11}: {e.action_space}  | config = {ACTIONS[act]}")
    e.close()
print("Les 9 actions de DiscreteAction = {-1, 0, +1} (accélération) x {-1, 0, +1} (braquage), remis à l'échelle :")
print(list(itertools.product([-1, 0, 1], repeat=2)))
''')

set_code(cells[i_obs], r'''
######### YOUR CODE HERE #########
obs, info = env_explore.reset(seed=0)
print("Observation par défaut :", env_explore.observation_space)
print("Config :", env_explore.unwrapped.config["observation"])
feats = env_explore.unwrapped.observation_type.features
display(pd.DataFrame(obs, columns=feats, index=["ego"] + [f"véhicule {i}" for i in range(1, len(obs))]).round(3))
print("info :", info)
env_explore.close()

# Les 4 observations étudiées
rows = []
for name in OBSERVATIONS:
    e = gym.make("highway-fast-v0", config=make_config(name))
    o, _ = e.reset(seed=0)
    rows.append(dict(observation=name, space=str(e.observation_space), taille=int(np.prod(o.shape)), dtype=str(o.dtype)))
    e.close()
display(pd.DataFrame(rows).set_index("observation"))
''')

obs_viz = code(r'''
# Visualisation des observations sur un même état
import matplotlib.pyplot as plt

def obs_of(name, seed=3, steps=3):
    e = gym.make("highway-fast-v0", config=make_config(name), render_mode="rgb_array")
    o, _ = e.reset(seed=seed)
    for _ in range(steps):  # IDLE
        o, *_ = e.step(1)
    frame = e.render()
    e.close()
    return o, frame

_, frame = obs_of("Kinematics")
occ, _ = obs_of("OccupancyGrid")
ttc, _ = obs_of("TimeToCollision")
gray, _ = obs_of("Grayscale")

fig, axes = plt.subplots(1, 4, figsize=(18, 3.2), gridspec_kw=dict(width_ratios=[3, 1, 1.4, 1.4]))
axes[0].imshow(frame); axes[0].set_title("Scène (rendu)")
axes[1].imshow(occ[0].T, cmap="Greys", origin="upper"); axes[1].set_title("OccupancyGrid : présence\n(11x11, ego en vert)")
axes[1].scatter([5], [5], marker="s", s=60, color="limegreen")
axes[2].imshow(ttc[1], cmap="Reds", aspect="auto", vmin=0, vmax=1)
axes[2].set_yticks([0, 1, 2], ["voie gauche", "même voie", "voie droite"]); axes[2].set_xlabel("horizon (s)")
axes[2].set_title("TimeToCollision (vitesse actuelle)\n1 = collision prévue / voie inexistante")
axes[3].imshow(gray[-1].T, cmap="gray"); axes[3].set_title("Grayscale (dernière des 4 frames)")
for ax in (axes[0], axes[1], axes[3]):
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/observations.png", dpi=150, bbox_inches="tight")
plt.show()
''')

choices_md = md(r'''
## Nos choix : observations, actions, algorithmes

### Observations (expérience 1)
| Observation | Ce que voit l'agent | Réseau |
|---|---|---|
| `Kinematics` (défaut) | tableau 5 × 5 : l'ego et les 4 véhicules les plus proches, `[presence, x, y, vx, vy]` relatifs et normalisés | MLP 256-256 |
| `OccupancyGrid` | grille égocentrée 11 × 11 (cases de 5 m, ±27,5 m) avec 4 canaux : présence, `vx`, `vy` relatifs, zone carrossable | MLP 256-256 |
| `TimeToCollision` | tenseur 3 × 3 × 10 : temps avant collision prédit, pour 3 vitesses × 3 voies × 10 s d'horizon | MLP 256-256 |
| `GrayscaleObservation` | 4 images 128 × 64 en niveaux de gris empilées (vue du dessus) | CNN (NatureCNN) |

Ces quatre observations vont de la plus « pré-digérée » (`TimeToCollision` résume directement le danger)
à la plus brute (`Grayscale`, où l'agent doit apprendre lui-même à extraire les véhicules des pixels).

### Actions (expérience 2)
| Action | Espace | Remarque |
|---|---|---|
| `DiscreteMetaAction` (défaut) | `Discrete(5)` | manœuvres de haut niveau, exécutées par des contrôleurs (suivi de voie, régulation de vitesse) |
| `DiscreteAction` | `Discrete(9)` | accélération ∈ {−5, 0, +5} m/s² × braquage ∈ {−10°, 0, +10°} |
| `ContinuousAction` | `Box([-1,1]²)` | même plage d'accélération et de braquage, en continu |

Le contrôle bas niveau (`Discrete`, `Continuous`) n'est pas jouable à 1 décision/s : on passe à
`policy_frequency = 5` (5 décisions par seconde) pour **toutes** les actions de l'expérience 2, méta-actions
comprises, afin que seule la nature de l'action change. On active aussi `offroad_terminal` (épisode terminé
si la voiture sort de la route) dans toutes les configs ; c'est sans effet pour les méta-actions.

### Algorithmes
- **DQN** (off-policy, value-based) : apprend $Q(s,a)$ par régression vers la cible de Bellman
  $r + \gamma \max_{a'} Q_{\bar\theta}(s',a')$, avec un *replay buffer* (réutilisation des transitions,
  décorrélation) et un réseau cible $\bar\theta$ (stabilité), exploration ε-greedy.
  Il ne fonctionne qu'avec des **actions discrètes** (`DiscreteMeta`, `Discrete`). Il est très efficace en
  échantillons, ce qui compte ici car la simulation est lente (~30 pas/s).
- **PPO** (on-policy, actor-critic, policy gradient) : maximise l'objectif « clippé »
  $\mathbb{E}[\min(\rho_t A_t, \mathrm{clip}(\rho_t, 1\pm\epsilon) A_t)]$ avec
  $\rho_t = \pi_\theta(a_t|s_t)/\pi_{\theta_\text{old}}(a_t|s_t)$ et des avantages GAE. Il accepte
  **tous** les espaces d'actions (catégorielle ou gaussienne), d'où son rôle d'algorithme de référence
  commun à toutes les combinaisons. Moins efficace en échantillons (les données sont jetées après chaque mise à jour).
- **SAC** (off-policy, actor-critic, entropie maximale) : pour l'action **continue**, c'est l'équivalent
  « replay buffer » de DQN : deux critiques $Q$ (on prend le min pour limiter la surestimation),
  un acteur gaussien et un bonus d'entropie réglé automatiquement pour l'exploration. Il ne gère que
  les actions continues.

Bilan : DQN et PPO pour les actions discrètes, PPO et SAC pour l'action continue. Chaque type d'action
est donc testé avec un algorithme off-policy et un algorithme on-policy.

### Protocole de comparaison
- **Même budget** dans chaque expérience : 20 000 pas à 1 Hz (expérience 1) et 100 000 pas à 5 Hz
  (expérience 2), soit dans les deux cas **20 000 s de conduite simulée**.
- **3 graines** (0, 1, 2) par combinaison ; on rapporte moyenne ± écart-type entre graines.
- **Mêmes épisodes d'évaluation** pour tous les agents : 50 épisodes avec `env.reset(seed=10000 + i)`,
  politique déterministe. Ces graines ne sont jamais utilisées à l'entraînement.
- **Métriques comparables entre configs** : taux de collision, durée de conduite sans accident (s, max 30),
  vitesse moyenne (m/s), distance parcourue, et le *retour normalisé en temps*
  (retour / `policy_frequency`, max 30 dans toutes les configs ; le retour brut à 5 Hz serait 5 fois plus grand).
- Hyperparamètres : ceux recommandés par highway-env pour DQN et PPO (γ = 0,8, lr = 5·10⁻⁴, réseaux
  256-256). À 5 Hz, on garde le **même horizon en secondes** : γ = 0,8^(1/5) ≈ 0,956, et le buffer, la
  fréquence de mise à jour du réseau cible et la taille des rollouts sont multipliés par 5.
- Courbes d'apprentissage en fonction des pas d'environnement **et** du temps réel (calculées sur les épisodes
  d'entraînement, moyenne glissante sur 100 épisodes).

Le code est dans le package `highway_rl/` (configs, entraînement, évaluation, figures). Les entraînements
sont lancés en parallèle (1 cœur par run). **Avec `RETRAIN = False`, les modèles et résultats déjà présents
dans `models/` et `results/` sont réutilisés** (seuls les runs manquants sont entraînés), ce qui permet
d'exécuter le notebook d'un seul coup en quelques minutes. `RETRAIN = True` relance tout (~5 h sur 4 cœurs CPU).
''')

# --------------------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------------------
set_code(cells[i_train], r'''
######### YOUR CODE HERE #########
from IPython.display import display

from highway_rl import plots
from highway_rl.configs import algo_kwargs
from highway_rl.experiments import act_runs, final_candidates, final_run, hp_runs, obs_runs
from highway_rl.training import load_model, load_results, run_all

RETRAIN = False             # True : réentraîne tous les agents (~5 h sur 4 cœurs CPU)
N_WORKERS = os.cpu_count()  # nombre de runs entraînés en parallèle

# Hyperparamètres utilisés (à 1 Hz et à 5 Hz)
hp_table = {f"{algo} @{pf}Hz": {k: v for k, v in algo_kwargs(algo, "Kinematics", pf, 0).items()}
            for algo, pf in [("DQN", 1), ("PPO", 1), ("DQN", 5), ("PPO", 5), ("SAC", 5)]}
display(pd.DataFrame(hp_table).fillna("").astype(str))
''')

exp1_md = md(r'''
## Expérience 1 : type d'observation (action `DiscreteMetaAction`, 1 Hz)
4 observations × {DQN, PPO} × 3 graines, 20 000 pas chacun.
''')

exp1_code = code(r'''
runs_obs = obs_runs()
run_all(runs_obs, n_workers=N_WORKERS, retrain=RETRAIN)
meta_obs, logs_obs, eval_obs = load_results(runs_obs)
display(plots.summary_table(meta_obs))
''')

exp1_plots = code(r'''
plots.learning_curves(logs_obs, x="timesteps", title="Expérience 1 : courbes d'apprentissage (pas d'environnement)",
                      save="exp1_curves_steps.png")
plots.learning_curves(logs_obs, x="wall_time", metrics=("crashed", "return_1hz"),
                      title="Expérience 1 : courbes d'apprentissage (temps réel)", save="exp1_curves_time.png")
plots.eval_bars(meta_obs, title="Expérience 1 : évaluation sur 50 épisodes communs (points = graines)",
                save="exp1_eval.png")
''')

exp1_analysis = md(r'''
### Analyse de l'expérience 1
_EXP1_ANALYSIS_
''')

exp2_md = md(r'''
## Expérience 2 : type d'action (observation `Kinematics`, 5 Hz)
3 actions × 2 algorithmes × 3 graines, 100 000 pas chacun (même temps de conduite simulé que l'expérience 1).
''')

exp2_code = code(r'''
runs_act = act_runs()
run_all(runs_act, n_workers=N_WORKERS, retrain=RETRAIN)
meta_act, logs_act, eval_act = load_results(runs_act)
display(plots.summary_table(meta_act))
''')

exp2_plots = code(r'''
plots.learning_curves(logs_act, x="timesteps", title="Expérience 2 : courbes d'apprentissage (pas d'environnement)",
                      save="exp2_curves_steps.png")
plots.learning_curves(logs_act, x="wall_time", metrics=("crashed", "return_1hz"),
                      title="Expérience 2 : courbes d'apprentissage (temps réel)", save="exp2_curves_time.png")
plots.eval_bars(meta_act, title="Expérience 2 : évaluation sur 50 épisodes communs (points = graines)",
                save="exp2_eval.png")
''')

exp2_analysis = md(r'''
### Analyse de l'expérience 2
_EXP2_ANALYSIS_
''')

exp3_md = md(r'''
## Expérience 3 : sensibilité aux hyperparamètres (Kinematics / DiscreteMeta / DQN)
Facteur d'actualisation γ ∈ {0,6 ; **0,8** ; 0,95} et taux d'apprentissage ∈ {10⁻⁴ ; **5·10⁻⁴** ; 2·10⁻³}
(en gras : la référence, issue de l'expérience 1), 3 graines, 20 000 pas.
''')

exp3_code = code(r'''
runs_hp = hp_runs()
run_all(runs_hp, n_workers=N_WORKERS, retrain=RETRAIN)
ref = [r for r in runs_obs if r.obs == "Kinematics" and r.algo == "DQN"]
meta_hp, logs_hp, eval_hp = load_results(ref + runs_hp)
display(plots.summary_table(meta_hp))
plots.learning_curves(logs_hp, x="timesteps", title="Expérience 3 : sensibilité de DQN aux hyperparamètres",
                      save="exp3_curves.png")
''')

exp3_analysis = md(r'''
### Analyse de l'expérience 3
_EXP3_ANALYSIS_
''')

final_md = md(r'''
## Modèle final
_FINAL_MD_
''')

set_code(cells[i_fancy], r'''
######### SOME OTHER FANCY TRAINING HERE #########
# Candidats au modèle final (voir highway_rl/experiments.py), sélection sur les épisodes de VALIDATION
import json

cands = final_candidates()
run_all(cands, n_workers=N_WORKERS, retrain=RETRAIN)
rows = []
for r in cands:
    m = json.loads(r.meta_path.read_text())
    rows.append({"candidat": r.name, "budget (pas)": r.timesteps, "entraînement (min)": round(m["train_time"] / 60),
                 "val : collisions": f"{m['val_collision_rate']:.0%}", "val : vitesse": round(m["val_mean_speed"], 1),
                 "val : retour normalisé": round(m["val_return_1hz"], 2),
                 "test : collisions": f"{m['collision_rate']:.0%}", "test : vitesse": round(m["mean_speed"], 1),
                 "test : retour normalisé": round(m["return_1hz"], 2)})
display(pd.DataFrame(rows).set_index("candidat"))

run_final = final_run()
print("Modèle final retenu (meilleur retour normalisé en validation) :", run_final.name)
meta_cands, logs_cands, _ = load_results(cands)
plots.learning_curves(logs_cands, x="timesteps", window=200, title="Candidats au modèle final : courbes d'apprentissage",
                      save="final_curves.png")
''')

set_code(cells[i_save], r'''
### SAVE YOUR FINAL MODEL
model_final = load_model(run_final)  # YOUR MODEL
config_final = run_final.config      # the env config used to train your final model (None = default config)
print(config_final)
model_final.save("highway_final")
''')

conclusion_md = md(r'''
# Conclusion
_CONCLUSION_
''')

new_cells = (
    cells[:i_obs + 1]
    + [obs_viz, choices_md]
    + cells[i_obs + 1:i_train + 1]
    + [exp1_md, exp1_code, exp1_plots, exp1_analysis,
       exp2_md, exp2_code, exp2_plots, exp2_analysis,
       exp3_md, exp3_code, exp3_analysis, final_md]
    + [cells[i_fancy], cells[i_save]]
    + cells[i_save + 1:i_bonus]
    + [conclusion_md]
    + cells[i_bonus:]
)

# Textes d'analyse (remplis à partir des résultats, voir tools/analysis_text.py)
try:
    sys.path.insert(0, "tools")
    from analysis_text import TEXTS
except ImportError:
    TEXTS = {}
for c in new_cells:
    if c.cell_type == "markdown":
        for k, v in TEXTS.items():
            c.source = c.source.replace(k, v.strip("\n"))

nb.cells = new_cells
nb.nbformat_minor = 5  # ids de cellules
for c in nb.cells:
    if "id" not in c:
        c.id = c.metadata.get("id") or uuid.uuid4().hex[:12]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbformat.validate(nb)
nbformat.write(nb, dst)
print("écrit :", dst, len(nb.cells), "cellules")
