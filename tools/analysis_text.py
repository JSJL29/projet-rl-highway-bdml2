"""Textes d'analyse insérés dans le notebook par build_notebook.py (rédigés à partir des résultats
de results/ ; les chiffres cités sont ceux des tableaux du notebook)."""

TEXTS = {}

TEXTS["_EXP1_ANALYSIS_"] = r"""
**Classement (évaluation, moyenne sur 3 graines).** `TimeToCollision` est la meilleure observation pour les
deux algorithmes : avec DQN elle donne le moins de collisions (25 % ± 8), le meilleur retour normalisé (24,7 / 30)
et la plus grande distance parcourue (761 m), avec un faible écart entre graines. Viennent ensuite
`OccupancyGrid` (≈ 20 / 30, mais plus de 50 % de collisions, car l'agent roule vite, ≈ 28,4 m/s), puis
`Kinematics` et `Grayscale` (≈ 18-20 / 30).

**Pourquoi TimeToCollision est la plus facile.** Elle donne directement à l'agent la grandeur qui détermine
la récompense de collision : pour chaque voie et chaque vitesse cible, *dans combien de secondes y aura-t-il
un choc ?* C'est exactement l'information dont les méta-actions ont besoin (changer de voie, accélérer ou
ralentir), dans un format compact (90 valeurs entre 0 et 1) et invariant (pas de positions absolues).
Avec `Kinematics` ou `OccupancyGrid`, le réseau doit d'abord *apprendre* à calculer ces distances et vitesses
relatives ; avec `Grayscale`, il doit en plus apprendre à détecter les véhicules dans les pixels.

**DQN vs PPO : vitesse d'apprentissage et comportement.** Les courbes montrent deux dynamiques très différentes :
- PPO progresse tout de suite (la collision chute dès 3 000-5 000 pas), mais converge souvent vers une politique
  **prudente** : il ralentit (22-23 m/s avec `Kinematics` et `Grayscale`) pour survivre, ce qui sacrifie la
  récompense de vitesse. Sa politique stochastique et ses mises à jour on-policy contraintes (clipping) le rendent stable mais
  peu efficace en échantillons pour sortir de cet optimum local.
- DQN reste mauvais tant que ε est élevé (ε décroît linéairement sur 70 % du budget, soit 14 000 pas), puis rattrape
  et dépasse PPO à la fin, avec des politiques plus rapides (26-28 m/s). Le *replay buffer* lui permet de réutiliser
  chaque transition de nombreuses fois. Il est aussi plus variable entre graines (p. ex. 38 % à 80 % de collisions
  pour `Kinematics`).

**Coût de calcul.** À budget égal en pas, les observations vectorielles coûtent 10-13 min par run (la simulation
domine), alors que `Grayscale` + CNN coûte 3 à 6 fois plus (40 min pour PPO, jusqu'à 1 h 50 pour DQN qui fait
une descente de gradient du CNN à chaque pas), pour un résultat moins bon (temps mesurés avec 4 runs en parallèle sur 4 cœurs ARM, certains runs ayant partagé le CPU avec un autre processus : ce sont des ordres de grandeur). Les courbes en temps réel le montrent bien :
à temps de calcul égal, `Grayscale` est nettement derrière.

**Limite.** 20 000 pas (≈ 700-1 000 épisodes) restent un budget court : aucune combinaison n'est encore sans
collision, et les courbes de DQN ne sont pas encore stabilisées. Le classement porte donc surtout sur la
*facilité* d'apprentissage, ce qui est précisément la question posée.
"""

TEXTS["_EXP2_ANALYSIS_"] = r"""
**Classement (évaluation, 5 Hz, 100 000 pas).** Les deux algorithmes acteur-critique sur action continue
obtiennent les meilleurs retours (PPO 22,2 et SAC 22,3 / 30), devant `Discrete` + PPO (21,1), puis les méta-actions
avec PPO (17,5). DQN échoue à 5 Hz, aussi bien avec les méta-actions (79 % de collisions) qu'avec `Discrete` (89 %).

**Le compromis vitesse / sécurité.** Le retour cache des comportements très différents :
- **PPO + Continuous** a le moins de collisions (5 %), mais roule lentement (16 m/s en moyenne, sous la plage
  [20, 30] m/s récompensée) et de façon très variable selon la graine (9 à 21 m/s) : il a appris « freiner = survivre ».
  On voit sur les courbes un effondrement de la vitesse vers 20 000-40 000 pas, puis une remontée lente.
- **SAC + Continuous** est le meilleur compromis : 11 % de collisions, 22,8 m/s, et le plus **stable entre graines**
  (± 2 % de collisions). L'entropie maximale entretient l'exploration et les deux critiques limitent la surestimation.
  En revanche c'est de loin le plus coûteux : ~2 h 50 par run (une mise à jour de 3 réseaux à chaque pas), contre ~22 min pour PPO.
- **PPO + Discrete** (9 actions) se place entre les deux (17 % de collisions, 20,6 m/s) avec une graine à 44 % :
  discrétiser l'action continue en 3 × 3 valeurs suffit à PPO pour apprendre une conduite correcte.

**Pourquoi DQN s'effondre à 5 Hz.** Trois effets se cumulent : (1) avec ε-greedy, une action aléatoire est tirée
*toutes les 0,2 s*, ce qui, en contrôle bas niveau (braquage ±10°), fait quitter la route en quelques pas
(courbe « durée » : épisodes de ~2 s au début, terminés par `offroad_terminal` et non par une collision, d'où un taux de collision
trompeusement bas au début) ; (2) l'horizon effectif en pas est 5 fois plus long (γ = 0,956), ce qui rend la
propagation de la valeur par bootstrap plus lente et plus bruitée ; (3) la conséquence d'une action est diluée
sur plusieurs pas, ce qui complique l'attribution du crédit, alors que les méta-actions à 1 Hz sont des décisions
« d'une seconde » dont l'effet est immédiat. PPO, qui explore avec une politique stochastique *apprise*
(et non uniforme), n'a pas ce problème.

**Méta-actions à 5 Hz vs 1 Hz.** Avec la même observation (`Kinematics`) et le même temps de conduite simulé, les
méta-actions donnent de *moins bons* résultats à 5 Hz qu'à 1 Hz (PPO : 17,5 contre 19,2 ; DQN : 15,3 contre 18,4) :
décider 5 fois par seconde n'apporte rien quand chaque décision est une manœuvre de plusieurs secondes, et rend
l'apprentissage plus difficile.
"""

TEXTS["_EXP3_ANALYSIS_"] = r"""
- **Facteur d'actualisation γ.** C'est le paramètre le plus influent sur le *comportement* : γ = 0,6 (horizon
  ≈ 2,5 s) donne un agent myope qui roule vite (28,6 m/s) mais percute (67 % de collisions) : il ne « voit » pas
  assez loin les conséquences d'une accélération. γ = 0,95 (horizon ≈ 20 s) donne l'agent le plus prudent
  (28 % de collisions en moyenne, durée 25 s) mais lent (22,4 m/s) et très variable entre graines (± 34 %).
  γ = 0,8, recommandé par highway-env, est un compromis.
- **Taux d'apprentissage.** 10⁻⁴ est trop lent pour 20 000 pas (73 % de collisions, le moins bon retour : 14,2) ;
  2·10⁻³ donne le meilleur retour (22,7 / 30, 42 % de collisions, 28 m/s) et la plus grande distance : avec un budget court,
  apprendre plus vite compte plus que la stabilité.
- Les écarts entre graines (souvent ± 10-30 points de collisions) sont du même ordre que les écarts entre réglages :
  c'est pourquoi on utilise 3 graines et on ne conclut que sur des écarts nets.
"""

TEXTS["_FINAL_MD_"] = r"""
**Protocole.** Le premier candidat est la meilleure combinaison des expériences 1 et 2 (meilleur retour normalisé
moyen sur 3 graines) : `TimeToCollision` / `DiscreteMeta` / DQN, avec un budget doublé (40 000 pas). On ajoute
trois candidats plus longs, inspirés des expériences 2 et 3 :
- le même agent avec 100 000 pas ;
- le même avec `learning_rate = 2e-3` (meilleur réglage de l'expérience 3) ;
- `Kinematics` / `Discrete` / PPO à 5 Hz, 300 000 pas (le meilleur compromis rapide de l'expérience 2).

Le modèle final est **choisi sur 50 épisodes de validation** (graines 20 000+), et non sur les épisodes de test
(graines 10 000+) utilisés partout ailleurs. Choisir sur le test surestimerait la performance rapportée.

**Résultat.** La validation retient `TimeToCollision` / `DiscreteMeta` / DQN à 40 000 pas, de peu devant la
version à 100 000 pas (retour de validation 25,0 contre 24,7, avec 24 % de collisions pour les deux). Sur le test,
cet agent fait 32 % de collisions à 28,7 m/s, pour un retour de 24,2 / 30.

L'écart entre ces deux candidats est dans le bruit : sur le test, l'ordre s'inverse (22 % de collisions et un retour de 25,8
pour la version à 100k). Avec 50 épisodes, l'écart-type d'un taux de collision de 25 % est d'environ 6 points.
On garde quand même la règle fixée à l'avance.

Allonger le budget n'apporte presque rien à DQN : ε atteint son minimum à 70 % de l'entraînement, et la politique
gloutonne plafonne vers 20-30 % de collisions à pleine vitesse (≈ 28,7 m/s), car la récompense pousse à rouler vite.
Le PPO 5 Hz à 300k pas est le plus sûr (6 % de collisions en validation, 14 % en test), mais roule à 21 m/s,
ce qui lui fait perdre presque toute la récompense de vitesse.

**Point de comparaison.** L'agent PPO *non entraîné* du début du notebook obtient déjà ≈ 21 / 30 à l'évaluation :
en mode déterministe, il choisit toujours `SLOWER`, roule à 20 m/s et ne percute jamais. La récompense par défaut
de highway-env rend cette politique triviale « prudente » très compétitive. Notre agent final la dépasse
(≈ 24-25 / 30) en roulant à ~28,7 m/s, au prix de 24 à 32 % d'épisodes terminés par une collision : c'est le compromis
vitesse / sécurité que la récompense par défaut encourage. Une récompense de collision plus forte le déplacerait vers
plus de sécurité.
"""

TEXTS["_CONCLUSION_"] = r"""
**La combinaison la plus facile à apprendre est `TimeToCollision` + `DiscreteMetaAction` (1 Hz), avec DQN.**
À budget égal, c'est elle qui obtient le meilleur retour normalisé (24,7 / 30 en moyenne sur 3 graines), le moins
de collisions parmi les agents rapides (25 %), une faible variance entre graines, et l'un des coûts de calcul
les plus bas (≈ 12 min par run sur un cœur CPU). Ce résultat s'explique par la combinaison :
- **une observation qui contient déjà la bonne abstraction** : le temps avant collision par voie et par vitesse est
  presque directement la valeur des méta-actions. Il n'y a pas de perception à apprendre, contrairement à `Kinematics`
  (géométrie relative à interpréter) ou à `Grayscale` (pixels, CNN, 3 à 6 fois plus de calcul pour un moins bon résultat) ;
- **des actions de haut niveau** : 5 manœuvres d'une seconde, exécutées par des contrôleurs, qui ne peuvent pas
  sortir de la route. L'espace à explorer est minuscule et chaque décision a un effet immédiat et lisible ;
- **un algorithme off-policy efficace en échantillons** : avec une simulation lente (~30 pas/s), le *replay buffer*
  de DQN réutilise chaque transition, alors que PPO jette ses données après chaque mise à jour et se contente d'une
  politique prudente et lente.

**Le contrôle bas niveau est apprenable, mais plus coûteux.** À 5 Hz, DQN échoue : l'exploration ε-greedy fait
sortir la voiture de la route et le crédit se dilue sur 5 fois plus de pas. Les méthodes acteur-critique
réussissent : SAC (action continue) est l'agent le plus stable entre graines (11 % ± 2 de collisions à 22,8 m/s),
mais coûte environ 8 fois plus de temps de calcul que PPO. PPO + `DiscreteAction` est le meilleur compromis
sécurité / coût, au prix d'une conduite plus lente.

**Choisir un algorithme selon les espaces.** Pour des actions discrètes et peu nombreuses à basse fréquence, DQN
est le plus efficace. Pour des actions continues, ou discrètes mais à haute fréquence, il faut un acteur-critique :
PPO pour un coût faible, SAC pour la stabilité.

**Limites et pistes.**
- Les budgets restent courts (20 000 s de conduite simulée) et aucun agent n'est sans collision.
- 3 graines × 50 épisodes laissent une incertitude de plusieurs points sur les taux de collision.
- On pourrait essayer SAC ou PPO avec `TimeToCollision`, une récompense de collision plus forte (le compromis
  vitesse / sécurité est fixé par la récompense par défaut), un γ adapté (0,9) et un budget plus long pour DQN, avec un ε
  qui décroît plus vite.
"""
