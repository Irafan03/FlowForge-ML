# Tests — Phase 3

Les tests couvrent l'entraînement et le Tracking sans accéder au store local du dépôt :

- `tests/test_training.py` vérifie le split stratifié reproductible, le pipeline et les métriques de test, ainsi que la sauvegarde locale d'un modèle chargeable et du rapport JSON.
- `tests/test_tracking.py` crée un run dans une base temporaire, puis relit ses paramètres, métriques, artefacts et Logged Model avec un nouveau client MLflow.
- `tests/test_api.py` vérifie les routes HTTP, une prédiction avec le modèle joblib local, les champs numériques et dimensions, un identifiant inconnu, un fichier manquant et une erreur d'inférence.

Lancer toute la suite depuis la racine :

```powershell
python -m pytest
```

Les tests d'intégration avec le backend FlowForge et Docker restent hors périmètre. Les tests d'API s'exécutent localement avec FastAPI TestClient; ils ne nécessitent ni le serveur MLflow ni le backend.
