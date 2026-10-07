# Roadmap théorique de l’apprentissage automatique

Objectif : relier les notions entre elles, corriger les confusions et disposer d’un ordre de travail adapté à un premier cours de maîtrise, comme IFT 6390. Cette roadmap est une proposition pédagogique, pas le programme officiel du cours.

## 1. Carte générale

Les numéros donnent un ordre conseillé. Les flèches indiquent les principaux liens de dépendance ; les branches non supervisée et par renforcement peuvent être approfondies après le socle commun.

```mermaid
flowchart TD
    A["0 · Prérequis mathématiques"] --> B["1 · Données, tâches et généralisation"]
    A --- A1["Probabilités, algèbre linéaire, dérivées et optimisation"]
    B --> S["Apprentissage supervisé"]
    B --> U["Apprentissage non supervisé"]
    B --> R["Apprentissage par renforcement"]
    S --> S1["Classification et régression"]
    U --> U1["Clustering, réduction de dimension, densité et génération"]
    R --> R1["États, actions, récompenses et politique"]
    S1 --> C["2 · Prédicteurs, scores et frontières"]
    C --> D["3 · Pertes, risques et décision de Bayes"]
    D --> E["4 · Apprentissage et optimisation"]
    D --> F["5 · Modèles probabilistes et vraisemblance"]
    E --- E1["Risque empirique, régularisation et gradient"]
    F --- F1["MLE, MAP, gaussiennes et entropie croisée"]
    E --> G["6 · Train, validation et test"]
    F --> G
    G --> H["7 · Généralisation et complexité"]
    H --> H1["Biais, variance, sous-apprentissage et surapprentissage"]
    H --> H2["Dimension, taille des données et coût de calcul"]
    H1 --> I["8 · Comparaison des méthodes"]
    H2 --> I
    I --- I1["KNN, Parzen, histogrammes, arbres, modèles linéaires et SVM"]
    I --> J["9 · Évaluation et diagnostic"]
    J --- J1["Métriques, calibration, courbes et incertitude"]
    J --> K["10 · Théorie avancée"]
    K --- K1["PAC, dimension VC, bornes et consistance"]
```

## 2. Objectif et types d’apprentissage

**Généraliser** signifie obtenir de bonnes performances sur des données nouvelles, pertinentes pour le problème. En prédiction supervisée, on cherche à apprendre une relation entre une entrée X et une cible Y. En non supervisé, on peut rechercher une structure, une représentation ou une distribution ; en renforcement, une stratégie de décision.

« Ne pas mémoriser » doit être nuancé : la mémorisation peut faire partie d’une méthode, comme KNN qui conserve les exemples. Le problème est de réussir sur les données connues tout en échouant sur les nouvelles. Une erreur d’entraînement nulle ne prouve à elle seule ni une bonne généralisation ni un surapprentissage.

Le cadre théorique initial suppose souvent des observations indépendantes et identiquement distribuées, issues d’une loi P. Les performances sur une population différente ne sont pas garanties par une évaluation sur P.

| Cadre | Informations disponibles | Objectif et exemples |
|---|---|---|
| Supervisé | Couples (x, y) dans les données d’apprentissage | Prédire une cible à partir d’une entrée |
| Non supervisé | Observations x sans cible fournie pour la tâche | Décrire la structure ou la distribution des données |
| Renforcement | Expériences comportant observations, actions et récompenses | Apprendre à agir pour maximiser un retour cumulé attendu |

Ce sont trois grands cadres classiques, pas une classification exhaustive. Le semi-supervisé combine des données étiquetées et non étiquetées. L’auto-supervisé construit des cibles à partir des données elles-mêmes, par exemple prédire un mot masqué.

**Classification.** La cible est une catégorie : Y appartient à {1, …, m}, ou à un ensemble de noms. Les nombres sont généralement des codes ; la classe 3 n’est pas nécessairement supérieure à la classe 2. Le cas multiclasse choisit une classe ; le cas multilabel peut attribuer plusieurs étiquettes au même exemple.

**Régression.** La cible est quantitative, souvent réelle ou vectorielle. « Sortie continue » est une bonne première approximation, mais on peut aussi modéliser une quantité discrète, par exemple un nombre d’événements par régression de Poisson.

**Non supervisé.** Les tâches comprennent le regroupement, la réduction de dimension, l’estimation de densité, l’apprentissage de représentations, la décomposition ou factorisation de matrices et la modélisation générative. La détection d’anomalies peut être non supervisée, semi-supervisée ou supervisée selon les données disponibles. Ces catégories se recoupent : une même méthode peut apprendre une densité puis servir à détecter des anomalies.

**Renforcement.** À l’instant t, un agent observe un état s_t, choisit une action a_t selon une politique π, reçoit une récompense r_t et poursuit l’interaction. Dans un cadre actualisé classique, il cherche à maximiser :

$$J(\pi)=\mathbb E_\pi\left[\sum_{t=0}^{\infty}\gamma^t r_t\right],\qquad 0\leq\gamma<1.$$

Le facteur γ pondère les récompenses futures. Une action peut avoir des conséquences différées ; la récompense ne fournit pas nécessairement la bonne action à choisir. Les notions centrales sont l’exploration, l’exploitation, les fonctions de valeur et les équations de Bellman. L’apprentissage peut également utiliser des expériences collectées auparavant.

## 3. Les objets à distinguer

Dans le cadre supervisé, écrivons :

$$D=\{(x_i,y_i)\}_{i=1}^{n},\qquad x_i\in\mathbb R^d.$$

- n : nombre d’observations ; d : nombre de caractéristiques.
- X et Y : variables aléatoires ; x_i et y_i : valeurs observées.
- P : distribution des exemples, généralement inconnue.
- f : prédicteur ; f(x) : prédiction pour une entrée x.
- H : famille de prédicteurs autorisés, appelée espace d’hypothèses.
- θ : paramètres appris dans une représentation f_θ.
- η : configuration d’hyperparamètres.
- A : procédure d’apprentissage qui transforme des données et une configuration en prédicteur : f̂_η = A(D_train ; η).

Exemple : pour f_θ(x)=wᵀx+b, les paramètres θ sont w et b. Le degré d’un modèle polynomial, le coefficient de régularisation, le nombre de voisins et la profondeur maximale d’un arbre sont des hyperparamètres. Une famille à architecture fixe et une méthode d’optimisation sont deux objets différents.

| Objet | Question |
|---|---|
| Famille de modèles | Quelles relations peut-on représenter ? |
| Fonction de perte | Comment pénalise-t-on une prédiction ? |
| Critère d’apprentissage | Quelle quantité globale cherche-t-on à améliorer ? |
| Algorithme d’optimisation | Comment cherche-t-on les paramètres ? |
| Protocole d’évaluation | Comment mesure-t-on la performance sur du nouveau ? |

Il n’existe pas un unique algorithme universel d’apprentissage. Le protocole train/validation/test organise les expériences ; il n’impose pas que toutes les méthodes utilisent une descente de gradient. KNN conserve les exemples et utilise une règle de voisinage ; les arbres utilisent habituellement une construction gloutonne.

## 4. Fonction de perte et risques

**La perte** L(y, f(x)) quantifie le coût d’une prédiction pour une observation.

| Tâche | Perte | Interprétation |
|---|---|---|
| Régression | (y − f(x))² | Pénalise fortement les grandes erreurs |
| Régression | $\lvert y-f(x)\rvert$ | Pénalise proportionnellement la distance |
| Classification | 1{f(x) ≠ y} | 0 si la prédiction est correcte, 1 sinon |
| Classification probabiliste | $-\log\widehat p(y\mid x)$ | Pénalise la faible probabilité attribuée à la vraie classe |

**Le risque espéré**, ou risque de population, est une moyenne probabiliste :

$$R(f)=\mathbb E_{(X,Y)\sim P}[L(Y,f(X))].$$

Ce n’est pas une somme brute sur « toute la population ». Avec une distribution discrète, c’est une somme pondérée par les probabilités ; avec une densité, une intégrale. Il est généralement impossible à calculer exactement parce que P est inconnue, mais il peut être calculable dans un problème théorique ou une simulation dont la loi est connue.

**Le risque empirique** sur un ensemble S de taille N est :

$$\widehat R_S(f)=\frac1N\sum_{(x_i,y_i)\in S}L(y_i,f(x_i)).$$

Donc la réponse à « quel dataset ? » est : celui indiqué par l’indice S.

| Quantité | Ensemble | Utilité |
|---|---|---|
| R̂_train(f) | Entraînement | Ajuster le modèle et diagnostiquer son adaptation aux données connues |
| R̂_val(f) | Validation | Comparer les configurations et choisir |
| R̂_test(f) | Test | Estimer la performance finale, après fixation des choix |

Dans « minimisation du risque empirique », on désigne normalement le risque d’entraînement. Pour un dataset fixé, somme et moyenne ont les mêmes minimiseurs si aucun autre terme n’intervient ; avec une régularisation, changer l’échelle sans adapter son coefficient modifie l’équilibre du critère.

Exemple inventé : sur trois observations, des pertes 1, 4 et 0 donnent un risque empirique de (1+4+0)/3 = 5/3. Les pertes sont individuelles ; le risque agrège ces pertes.

**Pourquoi ne pas minimiser directement la loss ?** C’est précisément ce que l’on fait, mais il faut préciser comment combiner les pertes de plusieurs observations. Le risque empirique est cette moyenne. Le problème théorique est que sa minimisation ne garantit pas automatiquement celle du risque de population.

**La décision de Bayes** fournit une référence idéale lorsque P est connue :

$$f^*(x)\in\arg\min_a\mathbb E[L(Y,a)\mid X=x].$$

Sous perte 0–1, elle choisit la classe la plus probable conditionnellement à x. Sous perte quadratique, elle prédit E[Y | X=x]. Sous perte absolue, elle prédit une médiane conditionnelle. La perte choisie détermine donc ce qu’est une prédiction optimale.

## 5. Apprendre, valider et tester

On commence par préciser la tâche, les données disponibles au moment de prédire et le critère d’évaluation. On définit ensuite les familles candidates et un protocole de séparation avant de développer ou ajuster les transformations apprises.

| Partie | Ce qu’on y fait | Ce qu’elle permet de décider |
|---|---|---|
| Train | Estimer les paramètres, ajuster les transformations, construire les voisins ou les branches d’un arbre | Le prédicteur obtenu pour une configuration fixée |
| Validation | Évaluer les candidats, choisir les hyperparamètres, le seuil ou le moment d’arrêt | La configuration retenue parmi celles essayées |
| Test | Évaluer le modèle final avec les choix figés | Une estimation de performance sur des observations indépendantes et comparables |

La validation influence donc le choix final : elle ne reste pas totalement « inconnue » du processus. Dans le protocole standard, elle ne sert pas à calculer les mises à jour des poids. L’arrêt anticipé choisit néanmoins un instant d’entraînement grâce à elle.

Une procédure courante, pour chaque configuration η, consiste à obtenir :

$$\widehat f_\eta=A(D_{train};\eta),$$

puis à sélectionner :

$$\widehat\eta\in\arg\min_\eta\widehat R_{val}(\widehat f_\eta).$$

On peut choisir avec une métrique différente de la perte d’apprentissage : par exemple entraîner par entropie croisée puis sélectionner avec une métrique de classification adaptée à l’objectif.

Après sélection, on peut réentraîner sur train + validation, avec les choix fixés et un protocole d’arrêt défini, puis évaluer sur test. On peut aussi conserver le modèle déjà sélectionné : le réentraînement n’est pas une obligation universelle. « Meilleur prédicteur » signifie ici meilleur candidat selon le protocole et les configurations essayées, pas meilleur prédicteur possible dans l’absolu.

**Exemple fictif avec KNN.** Sur 1 000 observations indépendantes, on réserve 600 exemples au train, 200 à la validation et 200 au test. On essaie k=1, 5 et 15. Les erreurs de validation sont respectivement 14 %, 9 % et 11 %. On retient k=5. On peut reconstruire KNN avec les 800 observations de développement, puis calculer son erreur sur les 200 observations de test. Une erreur de test de 10 % reste une estimation soumise à l’aléa de l’échantillon.

```mermaid
flowchart TD
    D["Données disponibles"] --> DEV["Données de développement"]
    D --> TEST["Test réservé"]
    DEV --> TR["Train"]
    DEV --> VA["Validation"]
    HP["Configuration candidate"] --> FIT["Ajustement sur train"]
    TR --> FIT
    FIT --> EVAL["Évaluation sur validation"]
    VA --> EVAL
    EVAL --> CHOICE{"Sélection terminée ?"}
    CHOICE -->|Non| HP
    CHOICE -->|Oui| FINAL["Choix figés ; modèle final"]
    DEV -->|Réentraînement possible| FINAL
    FINAL --> RESULT["Évaluation finale"]
    TEST --> RESULT
```

**Prétraitement et fuite d’information.** La moyenne et l’écart-type d’une standardisation, l’imputation et la PCA sont ajustés sur train, puis appliqués sans nouvel ajustement à validation et test. Lors d’un réentraînement final sur train + validation, ces étapes peuvent être réajustées sur ce nouvel ensemble. Le test reste exclu. La sélection de variables et les essais guidés par les résultats de test peuvent aussi provoquer une fuite.

**Validation croisée.** Réserver un test, puis partager les données de développement en K plis. À chaque tour, entraîner sur K−1 plis et valider sur le pli restant. Comparer les configurations à partir des performances obtenues sur les K plis. Chaque prétraitement appris doit être réajusté dans le train de chaque pli. Une validation croisée imbriquée sépare une boucle intérieure de sélection et une boucle extérieure d’évaluation de la procédure de sélection.

La séparation doit refléter la future utilisation : respecter l’ordre temporel pour une prévision et garder les observations d’un même individu dans un même groupe si l’objectif est de généraliser à de nouveaux individus. Il n’existe pas de proportion train/validation/test universellement optimale. Réutiliser le test pour corriger le modèle transforme son rôle en validation.

## 6. Apprentissage par minimisation et régularisation

Pour une famille H, la minimisation du risque empirique cherche :

$$\widehat f\in\arg\min_{f\in H}\widehat R_{train}(f).$$

Une version régularisée cherche plutôt :

$$\widehat f\in\arg\min_{f\in H}\left[\widehat R_{train}(f)+\lambda\Omega(f)\right].$$

Ω pénalise certaines propriétés du modèle ; λ règle le poids de cette pénalité et constitue un hyperparamètre. Par exemple, Ω(w)=||w||² favorise des coefficients de faible norme. Le terme de régularisation n’est pas une perte mesurée sur le test.

L’optimisation peut être analytique, itérative, gloutonne ou approximative. La descente de gradient met à jour les paramètres dans une direction qui diminue localement un objectif différentiable ; elle ne définit pas à elle seule le machine learning. Il faut distinguer erreur d’optimisation, erreur d’approximation liée à H et erreur d’estimation liée aux données finies.

## 7. Maximum de vraisemblance, MLE

Le maximum de vraisemblance est une méthode d’estimation des paramètres d’un modèle probabiliste. Les observations sont fixées ; on fait varier θ pour rechercher les paramètres qui leur attribuent la plus grande vraisemblance.

Dans un modèle supervisé p_θ(y | x), avec l’hypothèse usuelle d’indépendance conditionnelle des observations :

$$\mathcal L(\theta;D_{train})=\prod_{i=1}^{n_{train}}p_\theta(y_i\mid x_i).$$

Comme le logarithme est croissant :

$$\widehat\theta_{MLE}\in\arg\max_\theta\sum_i\log p_\theta(y_i\mid x_i)
=\arg\min_\theta\frac1{n_{train}}\sum_i-\log p_\theta(y_i\mid x_i).$$

La log-vraisemblance négative fournit donc une fonction de perte et relie MLE et risque empirique. Pour l’estimation de densité, on utilise p_θ(x_i) ; pour un modèle génératif supervisé, on peut utiliser p_θ(x_i,y_i).

La vraisemblance n’est pas P(θ | D). Cette dernière est une distribution a posteriori et requiert une approche bayésienne. Le MAP maximise p(θ | D), proportionnel à p(D | θ)p(θ) : il introduit un a priori sur les paramètres. Avec une variable continue, p_θ désigne une densité, pas la probabilité d’observer exactement une valeur.

**Exemple dérivé.** Pour un modèle de Bernoulli, θ est la probabilité de succès. Avec 7 succès et 3 échecs indépendants :

$$\mathcal L(\theta)=\theta^7(1-\theta)^3.$$

La dérivée du logarithme est 7/θ−3/(1−θ), qui s’annule en θ=0,7. Le MLE estime ici la probabilité par la fréquence observée. Il reste un estimateur à partir de données finies : il ne supprime pas le risque de surapprentissage ni les erreurs d’hypothèse sur le modèle.

## 8. Entropie croisée, pertes de substitution et gaussienne

**Entropie croisée en classification.** Si p̂_c(x) est la probabilité prédite pour la classe c et t_c vaut 1 pour la vraie classe, 0 sinon :

$$L_{CE}(t,\widehat p)=-\sum_{c=1}^{m}t_c\log\widehat p_c(x)=-\log\widehat p_y(x).$$

En binaire, avec y dans {0,1} et p̂=P̂(Y=1 | x) :

$$L_{CE}(y,\widehat p)=-y\log\widehat p-(1-y)\log(1-\widehat p).$$

Par exemple, attribuer 0,9 à la vraie classe donne environ 0,105 ; attribuer 0,1 donne environ 2,303. On utilise ici le logarithme naturel. La perte tient compte de la confiance, pas uniquement de la classe choisie.

**Perte de substitution.** On remplace une perte difficile à optimiser, souvent la perte 0–1, par un objectif plus pratique. La perte 0–1 est constante sur de grandes régions des paramètres et change brutalement lorsqu’une décision bascule. Sa minimisation directe est souvent difficile.

L’entropie croisée et la perte logistique sont des substitutions courantes pour la classification. Pour y dans {−1,+1} et un score g(x), la perte hinge est :

$$L_{hinge}(y,g(x))=\max(0,1-y g(x)).$$

Elle favorise une marge positive suffisante. Elle est convexe en g mais non différentiable au point anguleux ; on peut employer des sous-gradients. Une perte de substitution doit être choisie avec soin : l’optimiser dans une famille restreinte sur un échantillon fini ne garantit pas de minimiser exactement le taux d’erreur sur la population.

**Lien avec la gaussienne.** Dans une régression :

$$Y\mid X=x\sim\mathcal N(f_\theta(x),\sigma^2),$$

la perte de log-vraisemblance négative est :

$$-\log p_\theta(y\mid x)=\frac12\log(2\pi\sigma^2)+\frac{(y-f_\theta(x))^2}{2\sigma^2}.$$

Si σ² est fixe, minimiser cette expression en θ équivaut à minimiser l’erreur quadratique. Si la variance est également prédite, le terme logarithmique doit être conservé et l’objectif n’est plus seulement la MSE.

La formulation « entropie croisée et perte de substitution pour la gaussienne » mélange donc plusieurs niveaux. La gaussienne est une hypothèse de distribution ; l’entropie croisée est un critère probabiliste ; « substitution » décrit le rôle d’une perte par rapport à un autre objectif. Une entropie croisée entre distributions continues existe également. En estimation de densité, la log-vraisemblance négative empirique estime une entropie croisée avec le modèle.

## 9. Scores et frontières de décision

Un score g(x) attribue une valeur à une entrée. En classification binaire, une convention courante est de prédire +1 lorsque g(x)≥0, et −1 sinon. Le score n’est pas nécessairement une probabilité.

En multiclasse :

$$\widehat y(x)\in\arg\max_{c\in\{1,\ldots,m\}}g_c(x).$$

Pour un modèle probabiliste, on peut prendre g_c(x)=log P̂(Y=c | X=x). La frontière entre deux classes est située là où leurs scores gagnants deviennent égaux ; en multiclasse, il faut également qu’aucune troisième classe ne possède un score supérieur.

**Exemple à deux dimensions.** Si g(x)=2x₁−x₂+1, la frontière g(x)=0 est la droite x₂=2x₁+1. En dessous, g(x)>0 ; au-dessus, g(x)<0.

**Pour dessiner une frontière numériquement :**

1. Choisir deux caractéristiques, x₁ et x₂.
2. Construire une grille de couples dans le plan.
3. Calculer la classe prédite ou le score pour chaque point.
4. Colorier les régions et tracer le changement de classe, ou le niveau g=0 dans le cas binaire continu.
5. Superposer les observations et leurs vraies classes.

La frontière est dans l’espace des entrées, pas dans un axe supplémentaire de labels. Avec plus de deux caractéristiques, fixer les autres donne une coupe. Une projection ne montre pas nécessairement toute la frontière originale. Pour 1-NN euclidien, les régions de chaque exemple sont des cellules de Voronoï ; la frontière de classification conserve les séparations entre cellules de classes différentes.

## 10. Gaussiennes isotrope, diagonale et complète

Pour X dans R^d, on écrit X ~ N(μ,Σ). μ est le centre ; Σ est la matrice de covariance qui décrit les dispersions et les covariances. Pour une densité non dégénérée, Σ est définie positive.

| Structure | Covariance | Courbes de niveau en 2D | Paramètres libres de covariance |
|---|---|---|---|
| Isotrope | Σ=σ²I | Cercles | 1 |
| Diagonale | Σ=diag(σ₁²,…,σ_d²) | Ellipses alignées avec les axes | d |
| Complète | Σ symétrique définie positive | Ellipses pouvant être inclinées | d(d+1)/2 |

Dans une gaussienne multivariée, covariance diagonale implique indépendance des composantes. Cette implication est fausse en général pour une distribution quelconque. L’isotropie ne signifie pas que la moyenne est nulle.

Pour classifier avec des gaussiennes par classe, on modélise X | Y=c ~ N(μ_c,Σ_c) et on estime aussi la probabilité a priori π_c de la classe. Un score possible est :

$$g_c(x)=-\frac12\log|\Sigma_c|-\frac12(x-\mu_c)^T\Sigma_c^{-1}(x-\mu_c)+\log\pi_c,$$

à une constante commune aux classes près. Par la règle de Bayes, choisir le plus grand score revient à choisir la plus grande probabilité a posteriori.

Avec une covariance commune à toutes les classes, les différences de scores sont linéaires : LDA. Avec des covariances différentes, les frontières sont généralement quadratiques : QDA. « Diagonale » et « partagée entre les classes » sont deux contraintes distinctes ; une covariance diagonale différente selon la classe ne garantit pas une frontière linéaire.

## 11. Paramétrique et non paramétrique

Dans la distinction classique, un modèle paramétrique possède un nombre fixé de paramètres, indépendant du nombre d’exemples une fois la structure choisie. Une méthode non paramétrique peut accroître sa représentation ou sa complexité avec les données.

| Méthode | Lecture habituelle | Nuance |
|---|---|---|
| Régression linéaire | Paramétrique | Dimension d fixée : d+1 coefficients |
| Gaussienne | Paramétrique | Nombre de paramètres fixé par d et la structure de Σ |
| Réseau de neurones | Paramétrique, architecture fixée | Beaucoup de paramètres ne signifie pas non paramétrique |
| KNN | Non paramétrique | Stocke les observations ; k reste un hyperparamètre |
| Parzen / KDE | Non paramétrique | Un noyau par observation ; la bande passante h règle le lissage |
| Arbre non borné a priori | Non paramétrique | Sa structure peut croître avec les données |
| Histogramme avec résolution adaptable | Non paramétrique | Le nombre de cases peut croître avec n |

« Non paramétrique » ne signifie ni absence de paramètres, ni absence d’hypothèses. Avec un nombre de cases fixé une fois pour toutes, les masses d’un histogramme forment une représentation de dimension finie ; la classification dépend donc aussi du cadre asymptotique étudié.

Les histogrammes et Parzen servent directement à estimer une densité p(x). Pour les utiliser en classification, on peut estimer les densités par classe puis appliquer Bayes. Les versions usuelles de Parzen utilisent une fenêtre dure ou un noyau lisse. Un noyau gaussien n’impose pas que toute la population suive une seule gaussienne : la somme de nombreux noyaux peut produire une densité multimodale.

## 12. Dimensionnalité et complexités

**Malédiction de la dimensionnalité.** Une intuition précise vient d’un quadrillage : avec 10 intervalles par coordonnée, il faut 10^d cases pour couvrir un cube en dimension d. Cela donne 10²=100 cases en 2D et 10¹⁰ cases en 10D. Conserver le même nombre moyen d’observations par case exige donc beaucoup plus de données.

Ce raisonnement ne prouve pas que tout algorithme nécessite exponentiellement plus de données pour toute précision donnée. Il décrit une difficulté de couverture sans structure exploitable. Une faible dimension intrinsèque, une structure linéaire, la parcimonie ou d’autres hypothèses peuvent réduire considérablement cette difficulté. Des variables inutiles peuvent en outre dégrader la pertinence des distances.

**Complexité statistique.** C’est la capacité de la famille à représenter des relations variées et à s’adapter aux données. On étudie ses liens avec le surapprentissage, la taille d’échantillon et la régularisation. Exemples : degré polynomial, profondeur d’arbre, normes des coefficients. Le simple nombre de paramètres ne résume pas toujours la généralisation.

**Complexité de calcul.** C’est le temps et la mémoire nécessaires selon n et d. Il faut distinguer entraînement et prédiction. Pour une recherche KNN exhaustive, calculer les distances d’un nouveau point aux n exemples en dimension d coûte O(nd). Le coût de sélection des voisins s’ajoute selon l’implémentation ; trier toutes les distances coûte O(n log n), mais un tri complet n’est pas obligatoire. Le stockage des entrées coûte O(nd).

**Biais et variance.** Sous perte quadratique et les hypothèses usuelles, l’erreur attendue se décompose en biais au carré, variance et bruit irréductible. Cette formule ne se transpose pas telle quelle à toutes les pertes. Une forte flexibilité peut réduire le biais tout en augmentant la sensibilité à l’échantillon. Ce n’est pas une loi monotone universelle, notamment pour les modèles surparamétrés.

## 13. Programme de travail et critères de maîtrise

| Étape | Notions | Tu peux passer à la suite lorsque tu sais… |
|---|---|---|
| 0 | Probabilités conditionnelles, espérance, variance, covariance, vecteurs, matrices, normes, logarithmes et gradients | Manipuler $E[Y\mid X=x]$, une covariance et un gradient simple |
| 1 | Tâches, données, distribution et i.i.d. | Identifier X, Y, la population cible et le type de problème |
| 2 | H, f, θ, hyperparamètres, scores et décisions | Séparer famille de modèles, modèle entraîné et algorithme d’optimisation |
| 3 | Pertes, risques, Bayes et bruit irréductible | Calculer une perte et un risque empirique, puis expliquer ce qu’ils estiment |
| 4 | ERM, régularisation, convexité et gradient | Expliquer pourquoi minimiser l’erreur train ne suffit pas |
| 5 | Vraisemblance, MLE, MAP, gaussiennes et entropie croisée | Dériver la perte quadratique d’une hypothèse gaussienne |
| 6 | Train/validation/test, validation croisée et fuite de données | Concevoir une comparaison sans utiliser le test pour choisir |
| 7 | Biais/variance, capacité, dimension et coût de calcul | Distinguer manque de flexibilité, surapprentissage et difficulté d’optimisation |
| 8 | KNN, Parzen, histogrammes, arbres, modèles linéaires et SVM | Comparer hypothèses, hyperparamètres, frontières et coûts |
| 9 | Accuracy, précision, rappel, F1, ROC/PR, MAE, MSE, calibration et incertitude | Choisir une métrique adaptée à l’objectif et reconnaître les limites d’un score |
| 10 | Risque en excès, PAC, VC, concentration et consistance | Relier nombre de données, capacité et garanties sous hypothèses |

Pour la branche non supervisée : approfondir K-means, PCA, estimation de densité, mélanges gaussiens et EM ; étudier leurs objectifs et leur évaluation plutôt que supposer que les métriques de classification s’appliquent.

Pour la branche renforcement : étudier les processus de décision markoviens, les politiques, les fonctions de valeur, Bellman, l’exploration et l’apprentissage temporel. Le protocole supervisé de ce document n’est pas directement un algorithme de renforcement.

## 14. Questions de vérification

- [ ] Pourquoi KNN peut-il mémoriser les observations et pourtant généraliser ?
- [ ] Quelle différence fais-tu entre une cible quantitative et une catégorie codée par un nombre ?
- [ ] Pourquoi le risque espéré n’est-il pas une somme brute ?
- [ ] Sur quel ensemble est calculé le risque que tu minimises ?
- [ ] Pourquoi le score du meilleur candidat sur validation peut-il être optimiste ?
- [ ] À quel moment faut-il ajuster une standardisation lors d’une validation croisée ?
- [ ] Quelle hypothèse permet de factoriser une vraisemblance ?
- [ ] Pourquoi la vraisemblance n’est-elle pas une probabilité sur θ ?
- [ ] Quand une gaussienne conduit-elle à une perte quadratique ?
- [ ] Pourquoi la perte hinge peut-elle aider même sans être différentiable partout ?
- [ ] Un score de 3 peut-il être une probabilité ?
- [ ] Une covariance diagonale garantit-elle une frontière linéaire ?
- [ ] Pourquoi un histogramme est-il généralement étudié comme méthode non paramétrique ?
- [ ] L’exemple des 10^d cases prouve-t-il une loi universelle de taille d’échantillon ?
- [ ] Quelle différence fais-tu entre capacité statistique et coût de calcul ?

## Ressources primaires

Liens consultés le 30 septembre 2026. Les exemples numériques sont construits pour cette roadmap.

- [scikit-learn — Validation croisée](https://scikit-learn.org/stable/modules/cross_validation.html) : rôles des jeux de données et protocoles de séparation.
- [scikit-learn — Recherche d’hyperparamètres](https://scikit-learn.org/stable/modules/grid_search.html) : comparaison et sélection des configurations.
- [scikit-learn — Erreurs fréquentes](https://scikit-learn.org/stable/common_pitfalls.html) : transformations et fuite d’information.
- [Dive into Deep Learning — Régression linéaire](https://d2l.ai/chapter_linear-regression/linear-regression.html) : lien entre vraisemblance gaussienne et erreur quadratique.
- [Dive into Deep Learning — Régression softmax](https://d2l.ai/chapter_linear-classification/softmax-regression.html) : probabilités et entropie croisée.
- [Stanford CS229 — Notes du cours](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) : modèles probabilistes et estimation.
- [scikit-learn — LDA et QDA](https://scikit-learn.org/stable/modules/lda_qda.html) : hypothèses gaussiennes et frontières.
- [scikit-learn — Estimation de densité](https://scikit-learn.org/stable/modules/density.html) : noyaux et bande passante.
- [scikit-learn — Plus proches voisins](https://scikit-learn.org/stable/modules/neighbors.html) : méthodes à voisinage et recherche des voisins.
