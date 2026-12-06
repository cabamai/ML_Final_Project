import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from train_model import BEST_MODEL_PATH, DATA_DIR, load_features, load_targets

ROOT_DIR = Path(__file__).resolve().parent


def predict(model, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions in log1p space and original target units."""
    predictions_log = np.maximum(model.predict(features), 0)
    predictions = np.expm1(predictions_log)
    return predictions_log, predictions


def save_predictions(
    predictions_path: Path,
    predictions: np.ndarray,
    targets: np.ndarray | None = None,
) -> None:
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    columns = {"Predicted": predictions}
    if targets is not None:
        columns = {"Actual": targets, "Predicted": predictions}
    pd.DataFrame(columns).to_csv(predictions_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the saved model or make predictions for a data split."
    )
    parser.add_argument("--split", default="test", help="Dataset split name (default: test)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory containing split files (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=BEST_MODEL_PATH,
        help=f"Saved model path (default: {BEST_MODEL_PATH})",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Output CSV path (default: predictions/{split}_predictions.csv)",
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Make predictions without requiring a target file.",
    )
    args = parser.parse_args()

    features = load_features(args.data_dir, args.split)
    model = joblib.load(args.model)

    predictions_path = args.predictions or (
        ROOT_DIR / "predictions" / f"{args.split}_predictions.csv"
    )

    predictions_log, predictions = predict(model, features)

    if args.predict:
        save_predictions(predictions_path, predictions)
        print(f"Saved {len(predictions)} predictions to {predictions_path}")
        return

    targets = load_targets(args.data_dir, args.split, len(features))
    log_mse = mean_squared_error(np.log1p(targets), predictions_log)
    save_predictions(predictions_path, predictions, targets)

    print(f"{args.split} log1p-MSE: {log_mse:.6f}")
    print(f"Saved predictions to {predictions_path}")


if __name__ == "__main__":
    main()
