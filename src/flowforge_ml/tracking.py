"""Explicit MLflow Tracking for the existing classification training run."""

import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline


DEFAULT_TRACKING_URI = "http://127.0.0.1:5050"
DEFAULT_EXPERIMENT_NAME = "flowforge-classification"
LOGGED_MODEL_NAME = "sklearn-model"


def tracking_configuration() -> tuple[str, str]:
    """Return the tracking URI and experiment from the process environment."""

    return (
        os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME),
    )


def log_training_run(
    *,
    model: Pipeline,
    report: dict[str, Any],
    local_model_path: Path,
    tracking_uri: str,
    experiment_name: str,
) -> dict[str, str]:
    """Log parameters, held-out metrics, reports, and the fitted model to MLflow."""

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    split = report["split"]
    parameters = {
        "dataset": report["dataset"],
        "model": report["model"],
        "test_size": split["test_size"],
        "random_state": split["random_state"],
        "stratified": split["stratified"],
        "positive_label": "0 (malignant)",
        **model.get_params(deep=True),
    }
    # MLflow parameters are scalar strings. str() also handles optional values
    # returned by sklearn estimators without silently dropping them.
    parameters = {key: str(value) for key, value in parameters.items()}
    metrics = {
        key: float(value)
        for key, value in report["metrics"].items()
        if isinstance(value, (int, float))
    }

    with mlflow.start_run(run_name="breast-cancer-logistic-regression") as run:
        run_info = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "tracking_uri": tracking_uri,
        }
        mlflow.set_tags(
            {
                "dataset": "sklearn.load_breast_cancer",
                "model_family": "scikit-learn-pipeline",
                "evaluation_split": "stratified-test",
            }
        )
        mlflow.log_params(parameters)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(local_model_path), artifact_path="local-model")
        model_info = mlflow.sklearn.log_model(model, name=LOGGED_MODEL_NAME)
        run_info["model_id"] = model_info.model_id
        run_info["model_uri"] = model_info.model_uri
        mlflow.log_dict({**report, "tracking": run_info}, "evaluation.json")

    return run_info
