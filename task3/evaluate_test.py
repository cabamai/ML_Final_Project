import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "best_model.joblib"
DEFAULT_FEATURES = ROOT / "data" / "test.X"
DEFAULT_TARGETS = ROOT / "data" / "test.CT"
FEATURE_NAMES = ROOT / "data" / "feature_names.txt"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the saved best model on a labeled test set."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"Saved model artifact (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURES,
        help=f"Test feature file (default: {DEFAULT_FEATURES})",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=DEFAULT_TARGETS,
        help=f"Test label file (default: {DEFAULT_TARGETS})",
    )
    args = parser.parse_args()

    for path, description in (
        (args.model, "model artifact"),
        (args.features, "test feature file"),
        (args.targets, "test target file"),
        (FEATURE_NAMES, "feature-name file"),
    ):
        if not path.is_file():
            parser.error(f"{description} not found: {path}")

    return args


def load_test_data(features_path, targets_path, feature_names_path):
    feature_names = feature_names_path.read_text().splitlines()
    X_test = np.atleast_2d(np.loadtxt(features_path))
    y_test_raw = np.loadtxt(targets_path)

    if X_test.shape[1] != len(feature_names):
        raise ValueError(
            f"Test data has {X_test.shape[1]} columns, but "
            f"{feature_names_path.name} lists {len(feature_names)} features."
        )

    y_test_raw = np.atleast_1d(y_test_raw)
    if X_test.shape[0] != y_test_raw.shape[0]:
        raise ValueError(
            f"Test features have {X_test.shape[0]} rows, but targets have "
            f"{y_test_raw.shape[0]} rows."
        )
    if not np.isfinite(y_test_raw).all() or not np.isin(y_test_raw, [0, 1]).all():
        raise ValueError("Test targets must contain only finite 0/1 labels.")

    y_test = y_test_raw.astype(int)
    if np.unique(y_test).size != 2:
        raise ValueError("Test targets must contain both classes to calculate ROC AUC.")

    day_index = feature_names.index("day_of_year")
    day = X_test[:, day_index]
    X_test = np.column_stack(
        (
            X_test,
            np.sin(2 * np.pi * day / 365.25),
            np.cos(2 * np.pi * day / 365.25),
        )
    )
    return X_test, y_test


def evaluate(model_artifact, X_test, y_test):
    feature_indices = model_artifact["feature_indices"]
    threshold = float(model_artifact["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError(f"Saved classification threshold is invalid: {threshold}")
    if not feature_indices or max(feature_indices) >= X_test.shape[1]:
        raise ValueError("Saved model feature indices do not match test features.")

    probabilities = model_artifact["model"].predict_proba(
        X_test[:, feature_indices]
    )[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "ROC AUC": roc_auc_score(y_test, probabilities),
        "PR AUC": average_precision_score(y_test, probabilities),
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
    }

    print(f"Test rows: {len(y_test)}")
    print(f"Model feature group: {model_artifact['feature_group']}")
    print(f"Classification threshold: {threshold:.2f}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    print(f"Confusion matrix (threshold={threshold:.2f}):")
    print(f"  TN={tn}  FP={fp}")
    print(f"  FN={fn}  TP={tp}")


def main():
    args = parse_args()
    model_artifact = joblib.load(args.model)
    X_test, y_test = load_test_data(args.features, args.targets, FEATURE_NAMES)
    evaluate(model_artifact, X_test, y_test)


if __name__ == "__main__":
    main()
