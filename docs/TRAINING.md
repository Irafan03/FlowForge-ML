# Entraînement, validation et évaluation

## État de la phase 2

Le dépôt implémente un exemple reproductible fondé sur le dataset Wisconsin Diagnostic Breast Cancer embarqué dans scikit-learn. Le code est réparti entre `data.py`, `model.py`, `evaluation.py` et `train.py`; `tracking.py` journalise en MLflow sans modifier le pipeline. La commande entraîne et évalue, écrit le modèle et le rapport localement, puis crée un run MLflow par défaut. Utiliser `--no-tracking` pour ignorer le serveur.

## Données et préparation

Le chargement se fait par `sklearn.datasets.load_breast_cancer(as_frame=True)`. Le dataset contient 569 observations, 30 caractéristiques numériques calculées à partir d'images de masse mammaire et une cible binaire. Selon la convention de scikit-learn, `0 = malignant` et `1 = benign`. Le dataset est fourni avec scikit-learn, sans téléchargement réseau. C'est un dataset pédagogique historique, non une donnée de production ni un modèle à usage clinique. Source et description : [documentation officielle scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), qui identifie également la source originale UCI.

`make_split()` utilise `train_test_split` avec `test_size=0.2`, `random_state=42` et `stratify=y`. Les transformations ne voient le jeu de test qu'à l'évaluation : `StandardScaler` est dans le pipeline avec `LogisticRegression` et l'ajustement (`fit`) a lieu sur le train seulement. L'exemple n'a pas de valeurs manquantes connues dans les features de ce dataset; aucun imputer n'est nécessaire dans le pipeline actuel.

## Entraînement et validation

Le classifieur est une régression logistique (`max_iter=2000`, `random_state=42`) précédée d'une standardisation. Ce choix sert de baseline et n'est pas optimisé par recherche d'hyperparamètres. Le jeu de test stratifié de 20 % est réservé à l'évaluation finale. Les constantes sont dans `data.py` et `model.py`.

Le point d'entrée installé est `flowforge-train --output-dir artifacts`; l'équivalent depuis la racine est `python -m flowforge_ml.train --output-dir artifacts`. Le tracking est activé par défaut et suppose que le serveur décrit dans [MLflow](MLFLOW.md) est disponible. Pour exécuter seulement le pipeline localement, ajouter `--no-tracking`.

## Évaluation

`evaluate_model()` calcule accuracy, balanced accuracy, précision, rappel, F1 et ROC AUC en traitant la classe maligne (0) comme classe positive pour les métriques binaires; il enregistre aussi la matrice de confusion dans l'ordre [0 malin, 1 bénin] et le nombre d'exemples de test. La ROC AUC utilise la colonne de probabilité de la classe maligne. L'exécution vérifiée avec scikit-learn 1.9.0 a produit accuracy `0.9825`, balanced accuracy `0.9812`, precision/rappel/F1 malins `0.9762` et ROC AUC maligne `0.9954` sur 114 exemples, avec matrice `[[41, 1], [1, 71]]`. Ces métriques décrivent ce split uniquement et ne garantissent ni généralisation à d'autres données ni pertinence clinique.

Un seuil d'acceptation et une comparaison entre candidats restent à définir. Les métriques calculées sont journalisées dans MLflow comme décrit dans [MLflow](MLFLOW.md).

## Reproductibilité et artefacts attendus

Installer avec `python -m pip install -e ".[dev]"`, puis exécuter `flowforge-train --output-dir artifacts` ou `python -m flowforge_ml.train --output-dir artifacts`. Le répertoire contient `breast_cancer_logistic_regression.joblib` et `evaluation.json`. Le binaire est produit localement et peut varier selon les versions des bibliothèques; aucune empreinte ou verrouillage de dépendances n'est actuellement ajouté. Le chargement de joblib doit être réservé aux fichiers de confiance. Voir aussi [Cycle de vie du modèle](MODEL_LIFECYCLE.md).
