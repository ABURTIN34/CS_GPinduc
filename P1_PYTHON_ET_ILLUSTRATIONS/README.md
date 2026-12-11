De nombreux codes Python sont disponibles dans le dossier associé à ce projet. Voici la liste des sous-dossiers qui y figurent :

---

**`README.md`** contient des informations générales sur l'organisation du projet ainsi que sur les différents fichiers qui le composent.

---

**`C2_PROBLEME_GP_EXACT`** inclut les codes Python utilisés pour illustrer les problèmes de scalabilité de notre processus gaussien, notamment :

- **`SCALABILITE_INVERSE_MATRICE.ipynb`**, qui montre les problèmes de scalabilité liés à l'inverse matriciel
- **`TEMPS_CALCUL_EXACT_TAILLE_DATASET_GPFlow.ipynb`**, qui illustre les problèmes de scalabilité des GP exacts en utilisant **`GPFlow`**
- **`TEMPS_CALCUL_EXACT_TAILLE_DATASET_GPy.ipynb`**, qui illustre les problèmes de scalabilité des GP exacts en utilisant **`GPy`**

---

**`DATASETS`** contient les jeux de données utilisés dans le projet, notamment :

- **`Sarcos.csv`**
- **`Diamonds.csv`**
- **`Borehole.csv`**
- **`Borehole.py`**, qui permet de générer **`Borehole.csv`**

---

**`C4_IMAGES_POINTS_INDUITS`** regroupe les fichiers utilisés pour analyser les résultats des prédictions avec la méthode des points induits, avec notamment :

- **`ROLE_POINTS_INDUITS_GPy.ipynb`**, qui génère différents processus gaussiens avec un nombre variable de points induits

---

**`C4_FITC_VFE`** contient les fichiers liés à l'étude des méthodes FITC et VFE, avec des exemples comme :

- **`COMP_INDUITS_FITC_VFE.ipynb`**, illustrant les effets de l'optimisation des points induits et les problèmes rencontrés avec la méthode FITC

---

**`C4_TEMPS_RMSE_COMP_FITC_VFE`** permet de comparer les temps de calcul et les erreurs RMSE sur différents jeux de données pour évaluer les performances des méthodes FITC et VFE, incluant :

- **`COMPARAISON_TEMPS_RMSE_METHODES.ipynb`**, qui génère des graphiques pour évaluer les performances des méthodes
- Des fichiers **`.txt`** contenant les résultats

---

**`C4_METHOD_OPT`** est dédié à l'évaluation des performances des différentes méthodes d'optimisation, avec :

- **`EFFET_METHODE_OPTIMISATION.ipynb`**, qui analyse les performances des différentes méthodes d'optimisation
- Des fichiers **`.txt`** contenant les résultats

---

**`C4_INITIALISATION_ET_OPTIMISATION`** explore l'impact de l'optimisation des points induits, avec notamment :

- **`EFFET_OPTI_POINTS_INDUITS.ipynb`**, qui évalue l'importance de l'optimisation des points induits en fonction de leur initialisation
- Des fichiers **`.txt`** pour les résultats

---

**`C4_NOMBRE_POINTS_INDUITS`** étudie l'impact du nombre de points induits sur les performances, avec par exemple :

- **`RMSE_TEMPS_NOMBRE_POINTS_INDUITS.ipynb`**, qui évalue l'effet du nombre de points induits sur la précision et le temps de calcul

---

Les fichiers de **`C4_TAUX_INDUC_SCALABLE`** sont utilisés pour l'étude des différents taux de points induits pour optimiser les performances, incluant :

- **`TAUX_INDUC_CALCUL.ipynb`**, qui calcule la RMSE et le temps de calcul en fonction de différents taux de points induits
- **`TAUX_INDUC_TRACE.ipynb`**, qui permet de tracer différents graphiques basés sur les résultats précédents
- Des fichiers **`.txt`** pour les résultats des calculs

---

Les programmes du dossier **`C4_LIMITE_SCALABILITE`** sont associés à l'analyse des limites de scalabilité possibles, comprenant :

- **`LIMITE_SCALABLE.ipynb`**, qui exploite les résultats de la section précédente pour analyser les limites de scalabilité
- **`ESTIM_LIMITE_SCALABLE.ipynb`**, qui permet d'estimer le temps de calcul pour des datasets plus grands
- Des fichiers **`.txt`** contenant les résultats des estimations

---

Enfin, l'ensemble des graphes générés par l'utilisation de ces programmes est également disponible dans le dossier associé à ce rapport.
