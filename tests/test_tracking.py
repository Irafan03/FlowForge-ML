import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from flowforge_ml.train import train_and_evaluate


def test_tracking_run_is_queryable_and_persistent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifacts_dir = tmp_path / "training-output"

    report = train_and_evaluate(
        artifacts_dir,
        tracking_uri=tracking_uri,
        experiment_name="test-flowforge-classification",
    )
    run_id = report["tracking"]["run_id"]

    # Recreate the client to verify the run is persisted in the configured store.
    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["dataset"].startswith("scikit-learn load_breast_cancer")
    assert run.data.params["random_state"] == "42"
    assert run.data.metrics["recall_malignant"] == report["metrics"]["recall_malignant"]

    artifacts = client.list_artifacts(run_id)
    artifact_paths = {item.path for item in artifacts}
    assert "evaluation.json" in artifact_paths
    assert "local-model" in artifact_paths
    persisted_report = json.loads(
        Path(client.download_artifacts(run_id, "evaluation.json")).read_text(encoding="utf-8")
    )
    assert persisted_report["tracking"]["run_id"] == run_id

    # MLflow 3 stores a logged model as a run output, separately from the
    # run's ordinary artifact listing and from the Model Registry.
    assert run.outputs is not None
    assert report["tracking"]["model_id"] in {
        output.model_id for output in run.outputs.model_outputs
    }
    logged_model = client.get_logged_model(report["tracking"]["model_id"])
    assert logged_model.source_run_id == run_id
    assert client.list_logged_model_artifacts(logged_model.model_id)

    experiment_runs = client.search_runs([run.info.experiment_id])
    assert any(found.info.run_id == run_id for found in experiment_runs)
