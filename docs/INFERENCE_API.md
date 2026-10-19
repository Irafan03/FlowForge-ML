# API d'inférence

FastAPI charge le pipeline scikit-learn local une fois au démarrage du processus. Le chemin est lu dans `FLOWFORGE_MODEL_PATH`; par défaut il s'agit de `artifacts/breast_cancer_logistic_regression.joblib`, relatif au répertoire courant. Le fichier doit être un artefact joblib de confiance et compatible avec les versions scikit-learn installées.

L'API écoute par défaut sur `127.0.0.1:8001`; `FLOWFORGE_API_HOST` et `FLOWFORGE_API_PORT` permettent de configurer l'écoute. Elle ne lance pas MLflow, ne fait aucun appel Tracking pour une prédiction et ne charge aucun modèle depuis un Model Registry.

## `GET /health`

Modèle prêt :

```json
{"status":"ok","model_loaded":true,"ready":true}
```

Si le fichier est absent ou illisible, l'API démarre en état `not_ready`, inclut une erreur lisible, et répond `503` aux prédictions. Cela permet de diagnostiquer le chemin du modèle via le health check.

## `GET /models`

Retourne les modèles locaux effectivement chargés avec leur identifiant, leur type, le nombre et les noms des caractéristiques, et les labels. En l'absence de modèle, `models` est une liste vide. Pour cette phase, l'identifiant est `breast_cancer_logistic_regression`.

## `POST /predict`

Requête conforme à la forme attendue par le backend FlowForge (`model_id` et `input`) :

```json
{
  "model_id": "breast_cancer_logistic_regression",
  "input": {
    "mean radius": 17.99,
    "mean texture": 10.38
  }
}
```

L'extrait ci-dessus illustre la forme; une requête réelle doit donner **les 30 caractéristiques** listées par `/models`, chacune sous forme d'un nombre JSON fini. Un champ manquant, supplémentaire, non numérique, infini ou NaN reçoit HTTP `422`.

Exemple de réponse (les valeurs dépendent de l'entrée) :

```json
{
  "model_id": "breast_cancer_logistic_regression",
  "prediction": "malignant",
  "confidence": 0.98,
  "raw_output": {"malignant": 0.98, "benign": 0.02},
  "duration_ms": 1.2
}
```

Les colonnes de probabilités sont associées à la convention d'entraînement de scikit-learn : classe `0` = `malignant`, classe `1` = `benign`. `confidence` est la probabilité de la classe prédite. Erreurs : `404` pour un `model_id` inconnu, `422` pour une entrée invalide, `503` si le modèle n'est pas prêt, `500` si le modèle lève une erreur pendant l'inférence.

## Lancer

À la racine du dépôt, après installation des dépendances et présence du modèle :

```powershell
flowforge-api
```

Pour démarrer sur un autre fichier, définir `FLOWFORGE_MODEL_PATH` avant la commande. Le schéma interactif est à `http://127.0.0.1:8001/docs`.
