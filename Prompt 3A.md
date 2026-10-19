Agis comme un ingénieur MLOps Senior et Technical Writer spécialisé en scikit-learn, MLflow et FastAPI.

Analyse le repository `flowforge-ml` et crée une documentation fidèle au code existant.

Crée ou mets à jour :

1. `README.md` : objectifs, technologies, installation, entraînement, lancement de MLflow et prédiction.
2. `docs/ARCHITECTURE.md` : organisation du service ML et interactions avec le backend.
3. `docs/TRAINING.md` : préparation des données, entraînement, validation et évaluation.
4. `docs/MLFLOW.md` : tracking URI, expériences, runs, paramètres, métriques, artefacts, modèles et versions.
5. `docs/INFERENCE_API.md` : endpoints, schémas d'entrée et de sortie, erreurs et exemples de requêtes.
6. `docs/MODEL_LIFECYCLE.md` : enregistrement, versionnement, chargement, promotion et remplacement d'un modèle.
7. `docs/TESTING.md` : tests du modèle, de l'API et de l'intégration.
8. `docs/DEPLOYMENT.md` : Docker, configuration du serveur MLflow et stockage des artefacts.
9. `.env.example` : variables de configuration sans secrets.

Explique comment le backend transmet les données au service ML et comment la prédiction revient dans le workflow.

Distingue clairement MLflow Tracking, le stockage des artefacts et le Model Registry. Précise les dépendances et les conditions nécessaires à l'utilisation du Registry.

Ne prétends pas qu'un modèle est entraîné, enregistré ou disponible si ce n'est pas vérifié. Documente les limites et les éléments restant à implémenter.

Ne modifie pas le code métier uniquement pour faire correspondre la documentation à une architecture théorique. Termine par une liste des incohérences et des améliorations prioritaires.