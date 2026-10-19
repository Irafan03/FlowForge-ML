"""Scikit-learn estimator construction and fitting."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flowforge_ml.data import DatasetSplit


def build_model() -> Pipeline:
    """Create the preprocessing + classifier pipeline used by this example."""

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2_000, random_state=42)),
        ]
    )


def train_model(split: DatasetSplit) -> Pipeline:
    """Fit the full pipeline on the training partition only."""

    model = build_model()
    model.fit(split.X_train, split.y_train)
    return model
