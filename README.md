# FlowForge ML

Service pédagogique de classification avec entraînement et suivi MLflow, plus une API FastAPI d'inférence locale. Le pipeline existant `StandardScaler + LogisticRegression` classe les 30 caractéristiques numériques du dataset Wisconsin Diagnostic Breast Cancer de scikit-learn. Les labels suivent le dataset : `0 = malignant`, `1 = benign`. Ce modèle est un exemple technique et ne convient pas à un usage clinique.

## Installation

Python 3.10 ou plus récent est requis. Depuis la racine du dépôt :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Entraînement

L'entraînement sauvegarde le modèle dans `artifacts/breast_cancer_logistic_regression.joblib` et le rapport dans `artifacts/evaluation.json` :

```powershell
flowforge-train --output-dir artifacts --no-tracking
```

Pour consigner également le run dans MLflow, démarrez d'abord Tracking séparément (étape suivante), puis exécutez :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5050"
$env:MLFLOW_EXPERIMENT_NAME = "flowforge-classification"
flowforge-train --output-dir artifacts
```

## Démarrer les services

MLflow Tracking et l'API d'inférence sont deux processus indépendants. MLflow n'est pas appelé lors des prédictions.

**Terminal 1 — serveur MLflow local, port 5050 :**

```powershell
$artifactRoot = (Join-Path (Get-Location) 'mlartifacts').Replace('\','/')
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root $artifactRoot --host 127.0.0.1 --port 5050 --workers 1
```

**Terminal 2 — API d'inférence, port 8001 :**

```powershell
flowforge-api
```

L'API charge une fois au démarrage le fichier indiqué par `FLOWFORGE_MODEL_PATH`, ou par défaut `artifacts/breast_cancer_logistic_regression.joblib`, relatif au répertoire courant. Pour choisir un autre fichier :

```powershell
$env:FLOWFORGE_MODEL_PATH = "C:\chemin\vers\modele.joblib"
flowforge-api
```

L'hôte et le port de l'API se règlent avec `FLOWFORGE_API_HOST` et `FLOWFORGE_API_PORT` (défaut : `127.0.0.1:8001`). La configuration Tracking reste `MLFLOW_TRACKING_URI`, par défaut `http://127.0.0.1:5050` pour l'entraînement. `.env.example` est un exemple de configuration; aucun chargeur dotenv n'est activé.

## Contrat HTTP

- `GET http://127.0.0.1:8001/health` indique si le modèle est chargé et prêt.
- `GET http://127.0.0.1:8001/models` liste le modèle local réellement chargé; aucun Model Registry n'est utilisé.
- `POST http://127.0.0.1:8001/predict` accepte `model_id` et `input`.

L'identifiant disponible est `breast_cancer_logistic_regression`. `input` doit contenir exactement les 30 noms de caractéristiques numériques retournés par `/models`. Exemple complet basé sur une ligne du dataset :

```powershell
$body = @{
  model_id = "breast_cancer_logistic_regression"
  input = @{
    "mean radius" = 17.99; "mean texture" = 10.38; "mean perimeter" = 122.8; "mean area" = 1001.0
    "mean smoothness" = 0.1184; "mean compactness" = 0.2776; "mean concavity" = 0.3001
    "mean concave points" = 0.1471; "mean symmetry" = 0.2419; "mean fractal dimension" = 0.07871
    "radius error" = 1.095; "texture error" = 0.9053; "perimeter error" = 8.589; "area error" = 153.4
    "smoothness error" = 0.006399; "compactness error" = 0.04904; "concavity error" = 0.05373
    "concave points error" = 0.01587; "symmetry error" = 0.03003; "fractal dimension error" = 0.006193
    "worst radius" = 25.38; "worst texture" = 17.33; "worst perimeter" = 184.6; "worst area" = 2019.0
    "worst smoothness" = 0.1622; "worst compactness" = 0.6656; "worst concavity" = 0.7119
    "worst concave points" = 0.2654; "worst symmetry" = 0.4601; "worst fractal dimension" = 0.1189
  }
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8001/predict -ContentType "application/json" -Body $body
```

La réponse contient `prediction` (`malignant` ou `benign`), `confidence`, les probabilités par label dans `raw_output`, `model_id` et `duration_ms`. Entrée invalide : HTTP `422`; modèle absent/non chargé : `503`; identifiant inconnu : `404`; erreur d'inférence : `500`. La documentation OpenAPI est disponible à `http://127.0.0.1:8001/docs`.

## Tests

```powershell
python -m pytest
```

Les tests couvrent le pipeline et MLflow Tracking dans des emplacements temporaires, les trois routes, une prédiction avec le fichier entraîné présent, ainsi que les erreurs de validation et de chargement. Aucun test ne modifie `mlflow.db` ou `mlartifacts/` du dépôt.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [API d'inférence](docs/INFERENCE_API.md)
- [Entraînement et données](docs/TRAINING.md)
- [MLflow Tracking](docs/MLFLOW.md)
- [Démarrage local](docs/DEPLOYMENT.md)
- [Tests](docs/TESTING.md)
