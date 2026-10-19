"""Evaluation metrics for the binary breast-cancer classification example."""

from typing import Any

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from flowforge_ml.data import DatasetSplit


POSITIVE_LABEL = 0  # malignant, per sklearn's bundled dataset convention


def evaluate_model(model: Pipeline, split: DatasetSplit) -> dict[str, Any]:
    """Return held-out metrics; malignant is the positive class for P/R/F1/AUC."""

    predictions = model.predict(split.X_test)
    malignant_column = list(model.classes_).index(POSITIVE_LABEL)
    malignant_probabilities = model.predict_proba(split.X_test)[:, malignant_column]
    truth = split.y_test

    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "precision_malignant": float(
            precision_score(truth, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall_malignant": float(
            recall_score(truth, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "f1_malignant": float(
            f1_score(truth, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "roc_auc_malignant": float(
            roc_auc_score(truth == POSITIVE_LABEL, malignant_probabilities)
        ),
        "confusion_matrix_labels_0_malignant_1_benign": confusion_matrix(
            truth, predictions, labels=[0, 1]
        ).tolist(),
        "test_samples": int(len(truth)),
    }
