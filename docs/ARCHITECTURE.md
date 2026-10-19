# Architecture — Phase 3

## Périmètre

Le dépôt implémente le chargement et le split des données, l'entraînement du pipeline, l'évaluation sur le jeu de test, la sauvegarde locale, le suivi MLflow et une API HTTP locale d'inférence. L'intégration du nœud `ml_prediction` dans le backend reste hors périmètre.

```mermaid
flowchart LR
    D[Dataset Breast Cancer de scikit-learn] --> S[Split train/test stratifié]
    S --> M[StandardScaler + LogisticRegression]
    M --> E[Métriques sur test]
    M --> L[Modèle local joblib]
    M --> T[Run MLflow]
    E --> T
    T --> P[Paramètres et métriques]
    T --> A[Rapport JSON et copie joblib]
    T --> LM[Logged Model scikit-learn]
    T --> DB[(Backend SQLite)]
    A --> FS[(mlartifacts/)]
    L --> API[FastAPI :8001]
    API --> PRED[GET health/models<br/>POST predict]
```

## Modules

- `data.py` charge les données, définit les étiquettes et crée un split stratifié reproductible.
- `model.py` construit et ajuste le pipeline scikit-learn.
- `evaluation.py` calcule les métriques sur les lignes de test réservées.
- `train.py` orchestre l'entraînement, la sauvegarde locale et, si activé, le run MLflow.
- `tracking.py` enregistre les paramètres, métriques, tags, artefacts de run et Logged Model.
- `api.py` charge au démarrage le joblib local, expose les routes d'état, de découverte et de prédiction, sans appeler MLflow.

## Stockage

Le serveur MLflow utilise SQLite (`mlflow.db`) pour les métadonnées et `mlartifacts/` pour les fichiers. Le dossier `artifacts/` contient la sortie locale de la commande d'entraînement. Sauvegarder ensemble `mlflow.db` et `mlartifacts/` pour conserver un store cohérent.

Le store local peut contenir des données historiques issues d'essais ultérieurs. Le code d'entraînement de Phase 2 n'inscrit pas de modèle au Registry et n'en dépend pas.

## Inférence

L'API charge `artifacts/breast_cancer_logistic_regression.joblib` par défaut, ou le chemin configuré par `FLOWFORGE_MODEL_PATH`. Elle écoute par défaut sur `127.0.0.1:8001`; MLflow Tracking reste un processus distinct sur le port 5050. Le contrat de prédiction utilise `model_id` et les 30 caractéristiques sous `input`; le détail est dans [API d'inférence](INFERENCE_API.md).

## Suite prévue

La sélection/version de modèle via Registry, l'intégration backend et n8n, et Docker restent hors périmètre de la Phase 3.
