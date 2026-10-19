import json

import joblib
import numpy as np

from flowforge_ml.data import TARGET_NAMES, make_split
from flowforge_ml.evaluation import evaluate_model
from flowforge_ml.model import train_model
from flowforge_ml.train import train_and_evaluate


def test_split_is_stratified_reproducible_and_disjoint():
    first = make_split()
    second = make_split()

    assert len(first.X_train) + len(first.X_test) == 569
    assert set(first.X_train.index).isdisjoint(set(first.X_test.index))
    assert np.array_equal(first.y_train.to_numpy(), second.y_train.to_numpy())
    assert np.array_equal(first.y_test.to_numpy(), second.y_test.to_numpy())
    assert set(first.y_train.unique()) == {0, 1}
    assert set(first.y_test.unique()) == {0, 1}
    assert TARGET_NAMES == {0: "malignant", 1: "benign"}


def test_training_pipeline_predicts_and_evaluates_held_out_rows():
    split = make_split()
    model = train_model(split)
    metrics = evaluate_model(model, split)

    assert len(model.predict(split.X_test)) == len(split.y_test)
    assert set(metrics) >= {
        "accuracy",
        "balanced_accuracy",
        "precision_malignant",
        "recall_malignant",
        "f1_malignant",
        "roc_auc_malignant",
    }
    assert all(0.0 <= metrics[name] <= 1.0 for name in metrics if name != "confusion_matrix_labels_0_malignant_1_benign" and name != "test_samples")
    assert metrics["test_samples"] == len(split.y_test)
    assert np.asarray(metrics["confusion_matrix_labels_0_malignant_1_benign"]).shape == (2, 2)


def test_cli_training_persists_loadable_model_and_report(tmp_path):
    report = train_and_evaluate(tmp_path, track=False)
    model_path = tmp_path / "breast_cancer_logistic_regression.joblib"
    report_path = tmp_path / "evaluation.json"

    assert model_path.is_file()
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == json.loads(json.dumps(report))
    loaded_model = joblib.load(model_path)
    assert len(loaded_model.predict(make_split().X_test)) == report["metrics"]["test_samples"]
