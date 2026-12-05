from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline


SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
THRESHOLDS = np.arange(0.05, 0.96, 0.01)


def load_data():
    feature_names = (DATA_DIR / "feature_names.txt").read_text().splitlines()
    X_train = np.loadtxt(DATA_DIR / "train.X")
    y_train = np.loadtxt(DATA_DIR / "train.CT").astype(int)
    X_dev = np.loadtxt(DATA_DIR / "dev.X")
    y_dev = np.loadtxt(DATA_DIR / "dev.CT").astype(int)

    if X_train.ndim != 2 or X_dev.ndim != 2:
        raise ValueError("Training and development features must be 2D arrays.")
    if X_train.shape[1] != len(feature_names) or X_dev.shape[1] != len(feature_names):
        raise ValueError("Feature column counts do not match feature_names.txt.")
    if len(X_train) != len(y_train) or len(X_dev) != len(y_dev):
        raise ValueError("Feature and target row counts do not match.")

    return feature_names, X_train, y_train, X_dev, y_dev


def add_season_features(X, day_index):
    day = X[:, day_index]
    return np.column_stack(
        (
            X,
            np.sin(2 * np.pi * day / 365.25),
            np.cos(2 * np.pi * day / 365.25),
        )
    )


def create_models():
    return {
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_features="sqrt",
                        min_samples_leaf=3,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=400,
                        max_features="sqrt",
                        min_samples_leaf=3,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=SEED,
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def create_feature_groups(feature_names):
    bellingham_indices = [
        i
        for i, name in enumerate(feature_names)
        if not name.startswith("uil_") and name != "day_of_year"
    ]
    quillayute_indices = [
        i for i, name in enumerate(feature_names) if name.startswith("uil_")
    ]
    seasonal_indices = [len(feature_names), len(feature_names) + 1]

    return {
        "Bellingham": bellingham_indices + seasonal_indices,
        "Quillayute": quillayute_indices + seasonal_indices,
        "Both stations": (
            bellingham_indices + quillayute_indices + seasonal_indices
        ),
    }


def evaluate_models(X_train, y_train, X_dev, y_dev, feature_groups, models):
    cv = TimeSeriesSplit(n_splits=5)
    results = []

    for group_name, indices in feature_groups.items():
        print(f"\n{'=' * 65}\nFEATURE GROUP: {group_name}\n{'=' * 65}")
        Xtr = X_train[:, indices]
        Xdv = X_dev[:, indices]

        for model_name, model_template in models.items():
            cv_auc = []
            for train_indices, validation_indices in cv.split(Xtr):
                model = clone(model_template)
                model.fit(Xtr[train_indices], y_train[train_indices])
                probabilities = model.predict_proba(Xtr[validation_indices])[:, 1]
                cv_auc.append(
                    roc_auc_score(y_train[validation_indices], probabilities)
                )

            model = clone(model_template)
            model.fit(Xtr, y_train)
            probabilities = model.predict_proba(Xdv)[:, 1]
            best_threshold = max(
                (
                    (threshold, f1_score(y_dev, probabilities >= threshold))
                    for threshold in THRESHOLDS
                ),
                key=lambda score: score[1],
            )[0]
            predictions = (probabilities >= best_threshold).astype(int)

            result = {
                "Features": group_name,
                "Model": model_name,
                "CV AUC": np.mean(cv_auc),
                "Dev AUC": roc_auc_score(y_dev, probabilities),
                "Dev PR-AUC": average_precision_score(y_dev, probabilities),
                "Dev F1": f1_score(y_dev, predictions, zero_division=0),
                "Precision": precision_score(
                    y_dev, predictions, zero_division=0
                ),
                "Recall": recall_score(y_dev, predictions, zero_division=0),
            }
            results.append(result)
            print(
                f"{model_name:25s} "
                f"CV AUC={result['CV AUC']:.4f} "
                f"Dev AUC={result['Dev AUC']:.4f} "
                f"PR-AUC={result['Dev PR-AUC']:.4f} "
                f"F1={result['Dev F1']:.4f} "
                f"(threshold={best_threshold:.2f})"
            )

    return pd.DataFrame(results).sort_values("Dev F1", ascending=False)


def save_best_model(results, feature_groups, models, X_train, y_train, X_dev, y_dev):
    best_result = results.iloc[0]
    feature_indices = feature_groups[best_result["Features"]]
    best_model = clone(models[best_result["Model"]])
    best_model.fit(X_train[:, feature_indices], y_train)

    probabilities = best_model.predict_proba(X_dev[:, feature_indices])[:, 1]
    best_threshold = max(
        (
            (threshold, f1_score(y_dev, probabilities >= threshold))
            for threshold in THRESHOLDS
        ),
        key=lambda score: score[1],
    )[0]

    output_path = ROOT / "best_model.joblib"
    joblib.dump(
        {
            "model": best_model,
            "feature_group": best_result["Features"],
            "feature_indices": feature_indices,
            "threshold": best_threshold,
            "dev_auc": best_result["Dev AUC"],
            "dev_f1": best_result["Dev F1"],
            "random_seed": SEED,
        },
        output_path,
    )
    print(
        f"Saved best model ({best_result['Model']}, "
        f"{best_result['Features']}; Dev F1={best_result['Dev F1']:.4f}, "
        f"Dev AUC={best_result['Dev AUC']:.4f}, threshold={best_threshold:.2f}) "
        f"to {output_path.name}"
    )


def main():
    feature_names, X_train, y_train, X_dev, y_dev = load_data()
    day_index = feature_names.index("day_of_year")
    X_train = add_season_features(X_train, day_index)
    X_dev = add_season_features(X_dev, day_index)

    feature_groups = create_feature_groups(feature_names)
    models = create_models()
    results = evaluate_models(
        X_train, y_train, X_dev, y_dev, feature_groups, models
    )

    print("\nFINAL COMPARISON")
    print(results.to_string(index=False))
    results.to_csv(ROOT / "model_comparison.csv", index=False)
    save_best_model(
        results, feature_groups, models, X_train, y_train, X_dev, y_dev
    )


if __name__ == "__main__":
    main()
