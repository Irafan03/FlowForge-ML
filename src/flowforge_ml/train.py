"""Train, evaluate, and persist the example classifier locally."""

import argparse
import json
from pathlib import Path
from typing import Sequence

import joblib

from flowforge_ml.data import RANDOM_STATE, TEST_SIZE, TARGET_NAMES, make_split
from flowforge_ml.evaluation import evaluate_model
from flowforge_ml.model import train_model
from flowforge_ml.tracking import log_training_run, tracking_configuration


def train_and_evaluate(
    output_dir: Path,
    *,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    track: bool = True,
) -> dict[str, object]:
    """Train, evaluate, save locally, and optionally log one MLflow run."""

    split = make_split()
    model = train_model(split)
    metrics = evaluate_model(model, split)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "breast_cancer_logistic_regression.joblib")
    report: dict[str, object] = {
        "dataset": "scikit-learn load_breast_cancer (Wisconsin Diagnostic Breast Cancer)",
        "target_names": TARGET_NAMES,
        "model": "StandardScaler + LogisticRegression",
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "metrics": metrics,
    }
    if track:
        configured_uri, configured_experiment = tracking_configuration()
        run_info = log_training_run(
            model=model,
            report=report,
            local_model_path=output_dir / "breast_cancer_logistic_regression.joblib",
            tracking_uri=tracking_uri or configured_uri,
            experiment_name=experiment_name or configured_experiment,
        )
        report["tracking"] = run_info

    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for the fitted model and evaluation.json (default: artifacts/)",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="MLflow experiment (default: MLFLOW_EXPERIMENT_NAME or flowforge-classification)",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow Tracking URI (default: MLFLOW_TRACKING_URI or http://127.0.0.1:5050)",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Train and save locally without creating an MLflow run",
    )
    args = parser.parse_args(argv)
    report = train_and_evaluate(
        args.output_dir,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        track=not args.no_tracking,
    )
    print(json.dumps(report, indent=2))
    print(f"Saved model and report under {args.output_dir.resolve()}")
    if "tracking" in report:
        print(f"MLflow run: {report['tracking']['run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
