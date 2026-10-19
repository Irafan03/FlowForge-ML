"""Dataset loading and deterministic train/test splitting."""

from dataclasses import dataclass

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_NAMES = {0: "malignant", 1: "benign"}


@dataclass(frozen=True)
class DatasetSplit:
    """The dataset and its stratified train/test partition."""

    X_train: object
    X_test: object
    y_train: object
    y_test: object
    feature_names: tuple[str, ...]


def load_data() -> tuple[object, object, tuple[str, ...]]:
    """Load scikit-learn's built-in Wisconsin Diagnostic Breast Cancer data.

    Targets follow scikit-learn's convention: 0 is malignant and 1 is benign.
    The dataset is bundled with scikit-learn, so loading it requires no network
    access. It is a teaching/engineering example, not a clinical model.
    """

    dataset = load_breast_cancer(as_frame=True)
    return dataset.data, dataset.target, tuple(dataset.feature_names)


def make_split(
    *, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> DatasetSplit:
    """Load and stratify the data so both classes are represented in each set."""

    X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return DatasetSplit(X_train, X_test, y_train, y_test, feature_names)
