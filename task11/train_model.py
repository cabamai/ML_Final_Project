from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import random
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = ROOT_DIR / "model" / "sklearn_building_model.joblib"
DEV_PREDICTIONS_PATH = ROOT_DIR / "predictions" / "sklearn_dev_predictions.csv"
GRADIENT_BOOSTING_MODEL_PATH = ROOT_DIR / "model" / "gradient_boosting_model.joblib"
GRADIENT_BOOSTING_DEV_PREDICTIONS_PATH = (
    ROOT_DIR / "predictions" / "gradient_boosting_dev_predictions.csv"
)
GRADIENT_BOOSTING_FEATURE_IMPORTANCE_PATH = (
    ROOT_DIR / "sklearn_gradient_boosting_feature_importance.csv"
)
SELECTED_MODEL_PATH = ROOT_DIR / "model" / "selected_feat_gradboost_model.joblib"
SELECTED_DEV_PREDICTIONS_PATH = (
    ROOT_DIR / "predictions" / "selected_feat_gradboost_dev_predictions.csv"
)
BEST_MODEL_PATH = ROOT_DIR / "model" / "best_model.joblib"
SELECTED_FEATURE_COUNT = 15
SEED = 42

CATEGORICAL_COLUMNS = [
    "BuildingType",
    "Neighborhood",
    "CouncilDistrictCode",
    "ZipCode",
    "EPAPropertyType",
    "LargestPropertyUseType",
    "SecondLargestPropertyUseType",
    "ThirdLargestPropertyUseType",
    "Demolished",
]

def load_features(data_dir: Path, split: str) -> pd.DataFrame:
    with (data_dir / "feature_names.txt").open(encoding="utf-8") as file:
        input_columns = [line.strip() for line in file if line.strip()]

    input_path = data_dir / f"{split}.X"
    values = np.atleast_2d(np.loadtxt(input_path, dtype=float))

    # sanity check: number of columns matched file
    if values.shape[1] != len(input_columns):
        raise ValueError(
            f"{input_path}: expected {len(input_columns)} input columns, "
            f"got {values.shape[1]}"
        )

    numeric = pd.DataFrame(values, columns=input_columns)
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    categorical_path = data_dir / f"{split}.txt"
    rows = []

    with categorical_path.open(encoding="utf-8") as file:
        for line in file:
            row = {}
            for item in line.strip().split("|"):
                if "=" in item:
                    key, value = item.split("=", 1)
                    value = " ".join(value.strip().casefold().split())
                    row[key.strip()] = value or "__MISSING__"
            rows.append(row)

    categorical = pd.DataFrame(rows)

    for column in CATEGORICAL_COLUMNS:
        if column not in categorical.columns:
            categorical[column] = "__MISSING__"
    categorical = categorical[CATEGORICAL_COLUMNS].fillna("__MISSING__").astype(str)


    if len(numeric) != len(categorical):
        raise ValueError(
            f"{split}: numeric and categorical row counts differ "
            f"({len(numeric)} != {len(categorical)})"
        )
    if numeric.empty:
        raise ValueError(f"{split}: no feature rows found")

    return pd.concat([numeric, categorical], axis = 1)


def load_targets(data_dir: Path, split: str, row_count: int) -> np.ndarray:
    target_path = data_dir / f"{split}.RT"
    targets = np.atleast_1d(np.loadtxt(target_path, dtype=float))

    if len(targets) != row_count:
        raise ValueError(
            f"{target_path}: expected {row_count} targets, got {len(targets)}"
        )

    if not np.isfinite(targets).all() or (targets < 0).any():
        raise ValueError(f"{target_path}: targets must be finite and nonnegative")

    return targets


def build_preprocessor(
        input_columns: list[str], sparse_output: bool, categorical_columns: list[str] | None = None,
        ) -> ColumnTransformer:
    if categorical_columns is None:
        categorical_columns = CATEGORICAL_COLUMNS

    preprocessor = ColumnTransformer(
        transformers = [
            ("input", SimpleImputer(strategy = "median"), input_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown = "ignore", min_frequency = 10, sparse_output = sparse_output),
                categorical_columns
            ),
        ],
        sparse_threshold = 1.0 if sparse_output else 0.0,
    )
    return preprocessor


def build_model(input_columns: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(input_columns, sparse_output=True)),
            (
                "regressor",
                RandomForestRegressor( n_estimators=300, max_features=0.8, min_samples_leaf=2, random_state=471, n_jobs=-1,),
            ),
        ]
    )


def build_gradient_boosting_model( input_columns: list[str], categorical_columns: list[str] | None = None, ) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "preprocessor", 
                build_preprocessor( input_columns, sparse_output=False, categorical_columns=categorical_columns, ),
            ),
            (
                "regressor",
                GradientBoostingRegressor(random_state=471),
            ),
        ]
    )

def get_feature_importances( model: Pipeline, input_columns: list[str] ) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = model.named_steps["regressor"].feature_importances_
    grouped_importances = []

    for column in input_columns:
        mask = feature_names == f"input__{column}"
        grouped_importances.append((column, float(importances[mask].sum())))

    for column in CATEGORICAL_COLUMNS:
        prefix = f"categorical__{column}_"
        mask = np.array([name.startswith(prefix) for name in feature_names])
        grouped_importances.append((column, float(importances[mask].sum())))

    return (
        pd.DataFrame(grouped_importances, columns=["Feature", "Importance"])
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    (ROOT_DIR / "model").mkdir(parents=True, exist_ok=True)
    (ROOT_DIR / "predictions").mkdir(parents=True, exist_ok=True)

    with (DATA_DIR / "feature_names.txt").open(encoding="utf-8") as file:
        numeric_columns = [line.strip() for line in file if line.strip()]

    train_features = load_features(DATA_DIR, "train")
    dev_features = load_features(DATA_DIR, "dev")
    train_targets = load_targets(DATA_DIR, "train", len(train_features))
    dev_targets = load_targets(DATA_DIR, "dev", len(dev_features))

    # models to be trained, subject to change
    models = [
        (
            "Random Forest",
            build_model(numeric_columns), MODEL_PATH, DEV_PREDICTIONS_PATH,
        ),
        (
            "Gradient Boosting",
            build_gradient_boosting_model(numeric_columns), GRADIENT_BOOSTING_MODEL_PATH, GRADIENT_BOOSTING_DEV_PREDICTIONS_PATH,
        ),
    ]

    log_targets = np.log1p(train_targets)
    dev_log_targets = np.log1p(dev_targets)
    model_scores = []

    # trains the selected models
    for name, model, model_path, predictions_path in models:
        model.fit(train_features, log_targets)

        dev_predictions_log = np.maximum(model.predict(dev_features), 0)
        dev_mse = mean_squared_error(dev_log_targets, dev_predictions_log)
        dev_predictions = np.expm1(dev_predictions_log)
        model_scores.append((dev_mse, name, model))

        joblib.dump(model, model_path, compress = 3)
        pd.DataFrame (
            {"Actual": dev_targets, "Predicted": dev_predictions}
        ).to_csv(predictions_path, index = False)

        print(f"{name} dev log1p-MSE: {dev_mse:.3f}")
        print(f"Saved model to {model_path}")
        print(f"Saved dev predictions to {predictions_path}")

    gradient_boosting_model = models[1][1]

    # takes the most important features and trains a second model with the most important features
    # would like to seperate this into a different functions
    feature_importances = get_feature_importances(
        gradient_boosting_model, numeric_columns
    )

    selected_features = feature_importances["Feature"].head(
        SELECTED_FEATURE_COUNT
    ).tolist()
    feature_importances["Selected"] = feature_importances["Feature"].isin(
        selected_features
    )
    feature_importances.to_csv(GRADIENT_BOOSTING_FEATURE_IMPORTANCE_PATH, index=False)

    selected_numeric_columns = [
        column for column in numeric_columns if column in selected_features
    ]
    selected_categorical_columns = [
        column for column in CATEGORICAL_COLUMNS if column in selected_features
    ]
    selected_model = build_gradient_boosting_model(
        selected_numeric_columns, selected_categorical_columns
    )
    selected_model.fit(train_features, log_targets)

    selected_dev_predictions_log = np.maximum(
        selected_model.predict(dev_features), 0
    )
    selected_dev_mse = mean_squared_error(dev_log_targets, selected_dev_predictions_log)
    selected_dev_predictions = np.expm1(selected_dev_predictions_log)
    model_scores.append(
        (selected_dev_mse, "Feature-selected Gradient Boosting", selected_model)
    )


    #print selected features model performance
    joblib.dump(selected_model, SELECTED_MODEL_PATH, compress=3)
    pd.DataFrame(
        {"Actual": dev_targets, "Predicted": selected_dev_predictions}
    ).to_csv(SELECTED_DEV_PREDICTIONS_PATH, index=False)

    print(f"Feature-selected Gradient Boosting dev log1p-MSE: {selected_dev_mse:.6f}")
    print(f"Selected {len(selected_features)} features: {', '.join(selected_features)}")
    print(f"Saved feature importances to {GRADIENT_BOOSTING_FEATURE_IMPORTANCE_PATH}")
    print(f"Saved model to {SELECTED_MODEL_PATH}")
    print(f"Saved dev predictions to {SELECTED_DEV_PREDICTIONS_PATH}")


    # saves best model
    best_dev_mse, best_model_name, best_model = min(model_scores, key=lambda score: score[0])
    joblib.dump(best_model, BEST_MODEL_PATH, compress=3)
    print(
        f"Best model on dev set: {best_model_name} "
        f"(log1p-MSE: {best_dev_mse:.6f})"
    )
    print(f"Saved best model to {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
