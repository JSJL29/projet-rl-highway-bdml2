"""Génère le rapport PDF (rapport.pdf) à partir des résultats de results/ et des figures de figures/.

Usage : .venv/bin/python tools/build_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from highway_rl.experiments import act_runs, final_candidates, final_run, hp_runs, obs_runs
from highway_rl.training import load_results

# ----------------------------------------------------------------------------- polices
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
for name, file in [("Sans", "LiberationSans-Regular"), ("Sans-B", "LiberationSans-Bold"),
                   ("Sans-I", "LiberationSans-Italic"), ("Sans-BI", "LiberationSans-BoldItalic")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / f"{file}.ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-BI")

BODY = ParagraphStyle("body", fontName="Sans", fontSize=9.5, leading=12.2, alignment=TA_JUSTIFY,
                      spaceAfter=4)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=9.8, alignment=TA_CENTER,
                       textColor=colors.HexColor("#444444"), spaceAfter=6)
CELL = ParagraphStyle("cell", fontName="Sans", fontSize=8, leading=9.5)
TITLE = ParagraphStyle("title", fontName="Sans-B", fontSize=16, leading=20, alignment=TA_CENTER,
                       spaceAfter=4)
SUB = ParagraphStyle("sub", parent=BODY, alignment=TA_CENTER, fontSize=9.5,
                     textColor=colors.HexColor("#333333"))
H1 = ParagraphStyle("h1", fontName="Sans-B", fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#1f3b63"))

ACCENT = colors.HexColor("#1f3b63")
PAGE_W = A4[0] - 3.4 * cm


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return ListFlowable([ListItem(P(t), leftIndent=10, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=10, bulletFontSize=8)


def fig(path, caption, width=PAGE_W):
    w, h = PILImage.open(ROOT / path).size
    img = Image(str(ROOT / path), width=width, height=width * h / w)
    return KeepTogether([img, P(caption, SMALL)])


def table(header, rows, col_widths, highlight=None):
    data = [[P(f"<b>{h}</b>", CELL) for h in header]]
    data += [[P(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe6f0")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, ACCENT),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fb")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]
    if highlight is not None:
        style.append(("BACKGROUND", (0, highlight + 1), (-1, highlight + 1), colors.HexColor("#fff3c4")))
    t.setStyle(TableStyle(style))
    return t


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def summary_rows(runs, strip=""):
    meta, _, _ = load_results(runs)
    g = meta.groupby("combo").agg(
        col=("collision_rate", "mean"), col_sd=("collision_rate", "std"),
        speed=("mean_speed", "mean"), ret=("return_1hz", "mean"), ret_sd=("return_1hz", "std"),
        tmin=("train_time", lambda x: x.mean() / 60),
    ).sort_values("ret", ascending=False)
    rows = []
    for combo, r in g.iterrows():
        rows.append([combo.replace(strip, ""), f"{fr(100 * r.col, 0)} % ± {fr(100 * r.col_sd, 0)}",
                     fr(r.speed), f"{fr(r.ret)} ± {fr(r.ret_sd)}", fr(r.tmin, 0)])
    return rows


HEADER = ["Combinaison", "Collisions", "Vitesse (m/s)", "Retour / 30", "Entraîn. (min)"]
WIDTHS = [7.4 * cm, 2.6 * cm, 2.2 * cm, 2.4 * cm, 2.2 * cm]


def build(out: Path):
    s = []
    s.append(P("Apprentissage par renforcement sur <i>highway-env</i>", TITLE))
    s.append(P("Quelles observations et quelles actions sont les plus faciles à apprendre ?", SUB))
    s.append(P("Projet final — Reinforcement Learning, EFREI, groupe BDML2 — <i>Noms : à compléter</i>", SUB))
    s.append(Spacer(1, 6))

    # 1 ---------------------------------------------------------------------------------
    s.append(P("1. Objectif et environnement", H1))
    s.append(P(
        "Nous entraînons des agents de conduite sur <b>highway-fast-v0</b> (highway-env 1.12, Gymnasium 1.4, "
        "Stable-Baselines3 2.9). L'agent conduit 30 s sur une autoroute à 4 voies avec trafic ; la récompense "
        "par défaut favorise la vitesse (plage récompensée 20-30 m/s) et la voie de droite, et pénalise les "
        "collisions, qui terminent l'épisode. La question est : <b>quelle combinaison observation × action est la "
        "plus facile à apprendre</b>, et avec quel algorithme ? Nous comparons 4 types d'observation, 3 types "
        "d'action et 3 algorithmes (DQN, PPO, SAC), puis réglons deux hyperparamètres et entraînons un modèle final."))

    # 2 ---------------------------------------------------------------------------------
    s.append(P("2. Espaces étudiés et protocole", H1))
    s.append(bullets([
        "<b>Observations.</b> <i>Kinematics</i> : 5 véhicules × [présence, x, y, vx, vy], relatifs et normalisés. "
        "<i>OccupancyGrid</i> : grille égocentrée 11 × 11 de cases de 5 m (présence, vitesses, route). "
        "<i>TimeToCollision</i> : temps avant collision prédit pour 3 voies × 3 vitesses × 10 pas. "
        "<i>Grayscale</i> : 4 images 128 × 64 empilées, traitées par un CNN.",
        "<b>Actions.</b> <i>DiscreteMetaAction</i> : 5 manœuvres (changer de voie, accélérer, ralentir, rien) "
        "exécutées par des contrôleurs. <i>ContinuousAction</i> : accélération ±5 m/s² et braquage ±10°. "
        "<i>DiscreteAction</i> : le même espace discrétisé en 3 × 3 = 9 actions.",
        "<b>Algorithmes.</b> DQN (off-policy, actions discrètes), PPO (on-policy, 4 environnements parallèles, "
        "tous espaces), SAC (off-policy, actions continues). Réseaux 256-256, hyperparamètres inspirés des scripts "
        "officiels de highway-env, γ = 0,8 à 1 Hz.",
    ]))
    s.append(P(
        "<b>Comparaison équitable.</b> Chaque combinaison reçoit le même budget de pas d'environnement et est "
        "entraînée avec <b>3 graines</b> (0, 1, 2). Chaque agent est évalué de façon déterministe sur les "
        "<b>mêmes 50 épisodes de test</b> (graines 10 000 à 10 049). Les métriques sont le taux de collision, "
        "la durée sans accident, la vitesse moyenne et le <b>retour normalisé en temps</b> (retour divisé par la "
        "fréquence de décision, maximum 30 dans toutes les configurations), ce qui rend comparables des agents qui "
        "décident 1 ou 5 fois par seconde. Pour le contrôle bas niveau (5 Hz), on pose γ = 0,8<super>1/5</super> ≈ 0,956 "
        "afin de garder le même horizon en secondes, et <i>offroad_terminal</i> arrête l'épisode si la voiture "
        "quitte la route. Tout tourne sur CPU (4 cœurs ARM, 1 run par cœur) ; les temps sont des ordres de grandeur."))
    s.append(fig("figures/observations.png",
                 "Figure 1 — Les quatre observations pour une même scène (ego en vert)."))

    # 3 ---------------------------------------------------------------------------------
    s.append(P("3. Expérience 1 — Type d'observation (DiscreteMetaAction, 1 Hz, 20 000 pas)", H1))
    s.append(KeepTogether([table(HEADER, summary_rows(obs_runs(), " / DiscreteMeta"), WIDTHS, highlight=0),
        P("Tableau 1 — Évaluation sur 50 épisodes de test, moyenne ± écart-type sur 3 graines.", SMALL)]))
    s.append(P(
        "<b>TimeToCollision est nettement la plus facile.</b> Avec DQN elle donne le meilleur retour (24,7 / 30), "
        "le moins de collisions (25 %) et une faible variance entre graines ; elle est aussi la meilleure avec PPO. "
        "Elle fournit directement la grandeur qui décide de la récompense de collision (dans combien de temps "
        "y aura-t-il un choc, par voie et par vitesse), c'est-à-dire presque la valeur des méta-actions. Avec "
        "<i>Kinematics</i> ou <i>OccupancyGrid</i>, le réseau doit d'abord apprendre à calculer distances et "
        "vitesses relatives ; avec <i>Grayscale</i> il doit en plus détecter les véhicules dans les pixels, pour un "
        "coût de calcul 3 à 6 fois plus élevé et un résultat moins bon."))
    s.append(P(
        "<b>DQN contre PPO.</b> PPO progresse dès les premiers milliers de pas mais converge souvent vers une "
        "politique prudente et lente (22-23 m/s), qui perd la récompense de vitesse. DQN reste mauvais tant que "
        "ε est élevé, puis dépasse PPO avec des politiques plus rapides (26-28 m/s) : son <i>replay buffer</i> "
        "réutilise chaque transition, ce qui compte quand la simulation est lente. DQN varie plus d'une graine à l'autre."))
    s.append(fig("figures/exp1_eval.png", "Figure 2 — Expérience 1 : métriques d'évaluation (points = graines)."))

    # 4 ---------------------------------------------------------------------------------
    s.append(P("4. Expérience 2 — Type d'action (Kinematics, 5 Hz, 100 000 pas)", H1))
    s.append(P(
        "Toutes les configurations décident 5 fois par seconde, pour que le contrôle continu soit possible ; "
        "100 000 pas correspondent donc à 20 000 s de conduite simulée, comme dans l'expérience 1."))
    s.append(KeepTogether([table(HEADER, summary_rows(act_runs(), "Kinematics / "), WIDTHS),
        P("Tableau 2 — Évaluation sur 50 épisodes de test, moyenne ± écart-type sur 3 graines.", SMALL)]))
    s.append(fig("figures/exp2_curves_steps.png",
                 "Figure 3 — Expérience 2 : courbes d'apprentissage (moyenne glissante, bande = graines)."))
    s.append(P(
        "<b>Les acteurs-critiques réussissent, DQN échoue.</b> PPO et SAC en action continue ont les meilleurs "
        "retours (≈ 22 / 30). PPO continu fait le moins de collisions (5 %) mais roule à 16 m/s, sous la plage "
        "récompensée : il a appris que freiner permet de survivre. <b>SAC est le meilleur compromis</b> (11 % ± 2 de "
        "collisions à 22,8 m/s) et le plus stable entre graines, mais coûte environ 2 h 50 par run contre ~22 min pour "
        "PPO. PPO avec 9 actions discrètes se place entre les deux. DQN atteint 79 à 89 % de collisions à 5 Hz, "
        "pour trois raisons : une action ε-greedy aléatoire toutes les 0,2 s fait sortir la voiture de la route ; "
        "l'horizon en pas est 5 fois plus long, donc le bootstrap propage la valeur plus lentement ; et l'effet d'une "
        "action est dilué sur plusieurs pas. Enfin, à 5 Hz, les méta-actions font <i>moins bien</i> qu'à 1 Hz "
        "(PPO : 17,5 contre 19,2) : décider plus souvent n'aide pas quand chaque décision est une manœuvre longue."))

    # 5 ---------------------------------------------------------------------------------
    s.append(P("5. Expérience 3 — Hyperparamètres (Kinematics / DiscreteMeta / DQN)", H1))
    hp = summary_rows(hp_runs(), "Kinematics / DiscreteMeta / DQN ")
    pretty = {"gamma=0.6": "γ = 0,6", "gamma=0.95": "γ = 0,95",
              "learning_rate=0.0001": "lr = 1e-4", "learning_rate=0.002": "lr = 2e-3"}
    hp = [[pretty[r[0].strip("() ")]] + r[1:] for r in hp]
    hp.append(["référence (exp. 1) : γ = 0,8, lr = 5e-4"] + summary_rows(
        [r for r in obs_runs() if r.obs == "Kinematics" and r.algo == "DQN"])[0][1:])
    s.append(KeepTogether([table(["Réglage"] + HEADER[1:], hp, WIDTHS),
        P("Tableau 3 — Variation de γ et du taux d'apprentissage, 20 000 pas, 3 graines.", SMALL)]))
    s.append(P(
        "γ est le paramètre qui change le plus le <i>comportement</i> : γ = 0,6 (horizon ≈ 2,5 s) donne un agent "
        "myope, rapide (28,6 m/s) mais qui percute (67 %) ; γ = 0,95 donne l'agent le plus prudent (28 % de collisions) "
        "mais lent (22,4 m/s) et très variable (± 34 points). Pour le taux d'apprentissage, 10<super>-4</super> est trop "
        "lent pour ce budget, alors que 2·10<super>-3</super> donne le meilleur retour (22,7) : avec un budget court, "
        "apprendre vite compte plus que la stabilité. Les écarts entre graines sont du même ordre que certains écarts "
        "entre réglages, d'où l'intérêt de 3 graines."))

    # 6 ---------------------------------------------------------------------------------
    s.append(P("6. Modèle final", H1))
    s.append(P(
        "Nous entraînons quatre candidats inspirés des expériences précédentes et choisissons le modèle final sur "
        "<b>50 épisodes de validation</b> (graines 20 000+), distincts des épisodes de test, pour ne pas surestimer "
        "la performance rapportée."))
    meta, _, _ = load_results(final_candidates())
    chosen = final_run().name
    rows, hl = [], None
    for i, (_, r) in enumerate(meta.iterrows()):
        if r["name"] == chosen:
            hl = i
        rows.append([r.combo, f"{fr(100 * r.val_collision_rate, 0)} %", fr(r.val_return_1hz),
                     f"{fr(100 * r.collision_rate, 0)} %", fr(r.mean_speed), fr(r.return_1hz)])
    s.append(KeepTogether([table(["Candidat (graine 0)", "Coll. val.", "Retour val.", "Coll. test", "Vitesse test",
                    "Retour test"], rows,
                   [7.0 * cm, 1.8 * cm, 1.9 * cm, 1.8 * cm, 2.1 * cm, 2.2 * cm], highlight=hl),
        P("Tableau 4 — Candidats finaux ; en jaune, le modèle retenu sur la validation.", SMALL)]))
    s.append(P(
        "La validation retient <b>TimeToCollision / DiscreteMeta / DQN à 40 000 pas</b> (retour de validation 25,0). "
        "Sur le test, il fait 32 % de collisions à 28,7 m/s pour un retour de 24,2 / 30 ; la fonction d'évaluation "
        "du notebook lui donne 25,0 ± 7,6. La version à 100 000 pas est équivalente : l'ordre s'inverse sur le test, "
        "et avec 50 épisodes l'incertitude sur un taux de collision est d'environ 6 points. Allonger l'entraînement "
        "n'apporte presque rien à DQN. Point de comparaison : un PPO <i>non entraîné</i> choisit toujours "
        "« ralentir », ne percute jamais et obtient déjà ≈ 21 / 30. Notre agent fait mieux en roulant bien plus vite, "
        "au prix de collisions : c'est le compromis vitesse / sécurité que fixe la récompense par défaut."))

    # 7 ---------------------------------------------------------------------------------
    s.append(P("7. Conclusion", H1))
    s.append(P(
        "<b>La combinaison la plus facile à apprendre est TimeToCollision + DiscreteMetaAction (1 Hz) avec DQN.</b> "
        "Elle a le meilleur retour, peu de collisions pour un agent rapide, une faible variance et l'un des coûts les "
        "plus bas (≈ 12 min par run sur un cœur). Trois facteurs l'expliquent :"))
    s.append(bullets([
        "une observation qui contient déjà la bonne abstraction (le risque de collision par voie et par vitesse), "
        "donc rien à apprendre côté perception ;",
        "des actions de haut niveau : 5 manœuvres d'une seconde qui ne peuvent pas sortir de la route, soit un espace "
        "d'exploration minuscule et des effets immédiats ;",
        "un algorithme off-policy efficace en échantillons, adapté à une simulation lente.",
    ]))
    s.append(P(
        "Le contrôle bas niveau est apprenable, mais demande un acteur-critique (PPO pour un coût faible, SAC pour la "
        "stabilité) et plus de calcul ; DQN n'est adapté qu'à des actions discrètes peu nombreuses et peu fréquentes. "
        "<b>Limites :</b> budgets courts, aucun agent sans collision, et 3 graines × 50 épisodes laissent plusieurs "
        "points d'incertitude. <b>Pistes :</b> SAC ou PPO avec TimeToCollision, une pénalité de collision plus forte "
        "pour déplacer le compromis vers la sécurité, une décroissance de ε plus rapide et des budgets plus longs."))

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Sans", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"{doc.page}")
        canvas.drawString(1.7 * cm, 1.0 * cm, "Projet RL — highway-env — BDML2")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                            title="Projet RL highway-env — rapport", author="Groupe BDML2")
    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)


if __name__ == "__main__":
    out = ROOT / "rapport.pdf"
    build(out)
    print(out)
