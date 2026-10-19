Agis comme un ingénieur Machine Learning et MLOps Senior spécialisé en Python, scikit-learn, MLflow et FastAPI.

Développe le repository `flowforge-ml`, un service ML indépendant pour FlowForge AI.

### Objectif

Entraîner, évaluer, enregistrer et servir des modèles ML. Le backend doit pouvoir appeler le service pour obtenir une prédiction utilisable dans un workflow.

### Fonctionnalités

1. Créer un exemple de classification avec scikit-learn et un dataset documenté.
2. Séparer les données d'entraînement et de test correctement.
3. Entraîner et évaluer le modèle avec des métriques adaptées.
4. Enregistrer paramètres, métriques, artefacts et modèle dans MLflow.
5. Permettre de sélectionner un modèle enregistré et une version précise.
6. Exposer `/health`, `/models` et `/predict`.
7. Valider les entrées avec Pydantic.
8. Retourner une réponse JSON standardisée contenant le modèle, sa version, la prédiction et les probabilités si disponibles.
9. Gérer les erreurs, les données invalides, les modèles absents et les timeouts.
10. Ajouter les tests unitaires, d'intégration et les fichiers Docker nécessaires.

### Architecture

Séparer les modules de données, entraînement, évaluation, tracking MLflow, chargement des modèles, inférence et API.

### Contraintes

- Ne pas entraîner le modèle à chaque requête de prédiction.
- Charger les modèles de façon contrôlée et éviter les sources non fiables.
- Utiliser des variables d'environnement.
- Ne pas exposer publiquement MLflow sans protection adaptée.
- Documenter le stockage des artefacts et la persistance des données.
- Utiliser le Model Registry uniquement si le backend MLflow choisi le prend en charge.
- Ne pas confondre le service de tracking avec l'API d'inférence.
- Fournir un modèle réellement entraîné sur des données documentées.

### Ordre de développement

Phase 1 : entraînement et évaluation.
Phase 2 : tracking MLflow.
Phase 3 : chargement d'une version du modèle.
Phase 4 : API de prédiction.
Phase 5 : tests, Docker et intégration backend.

Pour chaque phase, fournis les fichiers complets, les commandes et les tests. Mets à jour la documentation lorsque les contrats changent. Attends ma validation entre les phases et ne déclare aucune fonctionnalité terminée sans vérification.