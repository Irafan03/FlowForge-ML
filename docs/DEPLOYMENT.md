# Démarrage local — Phase 3

La configuration locale sépare MLflow Tracking et l'API d'inférence. MLflow utilise SQLite pour ses métadonnées et un dossier local pour les artefacts. Aucun fichier Docker ou Docker Compose n'est fourni à cette phase.

Depuis la racine du dépôt, lancer le serveur dans un premier terminal :

```powershell
$artifactRoot = (Join-Path (Get-Location) 'mlartifacts').Replace('\','/')
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root $artifactRoot --host 127.0.0.1 --port 5050 --workers 1
```

Le Tracking et l'interface utilisateur sont disponibles sur `http://127.0.0.1:5050`. Lancer l'entraînement dans un second terminal :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5050"
$env:MLFLOW_EXPERIMENT_NAME = "flowforge-classification"
flowforge-train --output-dir artifacts
```

L'API utilise le modèle local produit par l'entraînement. Dans un autre terminal, depuis la racine du dépôt :

```powershell
flowforge-api
```

Elle écoute sur `http://127.0.0.1:8001` et expose `/health`, `/models`, `/predict` ainsi que `/docs`. Pour désigner un autre modèle local avant le lancement, définir `FLOWFORGE_MODEL_PATH`; l'hôte et le port sont configurables avec `FLOWFORGE_API_HOST` et `FLOWFORGE_API_PORT` (8001 par défaut). L'API ne démarre pas le serveur MLflow et les prédictions ne créent pas de runs.

`--no-tracking` permet un entraînement local sans créer de run. Les variables de `.env.example` sont fournies à titre d'exemple; aucun chargeur dotenv n'est configuré.

## Persistance et limites

Lancer MLflow depuis la racine pour que `mlflow.db` et `mlartifacts/` soient résolus au bon endroit. Arrêter puis redémarrer le serveur depuis ce même répertoire pour retrouver les données. Sauvegarder ensemble la base et le dossier d'artefacts. L'API et MLflow sont arrêtés séparément avec `Ctrl+C` dans leurs terminaux respectifs.

SQLite et le stockage local conviennent au développement sur une machine. Cette configuration n'apporte ni haute disponibilité, ni stockage partagé, ni sauvegarde automatique, ni authentification/TLS. Le serveur écoute sur loopback (`127.0.0.1`). La configuration Docker et le déploiement partagé restent à une phase ultérieure.
