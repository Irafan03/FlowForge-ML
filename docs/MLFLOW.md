# MLflow Tracking — Phase 2

## Configuration

Le client utilise `http://127.0.0.1:5050` par défaut et l'expérience `flowforge-classification`. Ces valeurs peuvent être remplacées par `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME` ou les options CLI correspondantes.

Pour le développement local, lancer MLflow depuis la racine du dépôt :

```powershell
$artifactRoot = (Join-Path (Get-Location) 'mlartifacts').Replace('\','/')
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root $artifactRoot --host 127.0.0.1 --port 5050 --workers 1
```

Dans un second terminal :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5050"
$env:MLFLOW_EXPERIMENT_NAME = "flowforge-classification"
flowforge-train --output-dir artifacts
```

`.env.example` est un exemple uniquement; aucun chargeur dotenv n'est configuré. `--no-tracking` exécute l'entraînement local sans se connecter à MLflow.

## Données enregistrées

Chaque entraînement crée un run avec :

- **Paramètres** : dataset et pipeline, split, graine, classe positive et paramètres scikit-learn.
- **Métriques** : accuracy, balanced accuracy, précision/rappel/F1 malins, ROC AUC malin, nombre d'échantillons de test.
- **Tags** : dataset, famille du modèle et split d'évaluation.
- **Artefacts de run** : `evaluation.json` et copie du pipeline joblib sous `local-model/`.
- **Logged Model** : pipeline sauvegardé avec le flavor scikit-learn comme sortie du run. MLflow 3 lui attribue un identifiant/URI `models:/m-<id>`.

Le **Logged Model** est la sortie attachée au run. Ce n'est pas une version du Model Registry (`models:/<nom>/<version>`). Le code Tracking de Phase 2 journalise le modèle comme Logged Model et ne contient pas de commande d'inscription Registry.

Le run `f34485c8c4d0467cacc5fd0e2f010887` a été vérifié après redémarrage du serveur : son statut, ses métriques, ses artefacts et sa sortie Logged Model ont été retrouvés par un nouveau client.

## Stockage

| Composant | Rôle | Configuration |
|---|---|---|
| Tracking Server | API et UI des expériences et runs | `http://127.0.0.1:5050` |
| Backend store | Expériences, runs, paramètres, métriques et tags | `sqlite:///mlflow.db` côté serveur |
| Artifact store | Fichiers et modèles des runs | `./mlartifacts` côté serveur |
| Logged Model | Pipeline MLflow attaché au run | sortie scikit-learn du run |

Le Tracking URI, le backend store et l'Artifact store sont trois configurations différentes. Sauvegarder ensemble `mlflow.db` et `mlartifacts/`.

## Conservation et limites

Le test `test_tracking_run_is_queryable_and_persistent` crée un store temporaire et vérifie la relecture avec un nouveau client. La vérification manuelle du run fourni a aussi confirmé son accès après redémarrage du serveur. SQLite et le disque local conviennent au développement mono-machine; aucune sauvegarde automatique, authentification, TLS ou haute disponibilité n'est configurée.

Le code de Phase 2 ne dépend pas du Model Registry. La base locale existante peut contenir des métadonnées historiques d'une inscription réalisée lors d'essais ultérieurs; ces données sont préservées et ne sont pas réécrites par cette remise au périmètre Phase 2.
