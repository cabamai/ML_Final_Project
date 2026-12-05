import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from train_model import BEST_MODEL_PATH, DATA_DIR, load_features, load_targets

ROOT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the saved best model on a labeled data split."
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
    args = parser.parse_args()

    features = load_features(args.data_dir, args.split)
    targets = load_targets(args.data_dir, args.split, len(features))
    model = joblib.load(args.model)

    predictions_log = np.maximum(model.predict(features), 0)
    log_mse = mean_squared_error(np.log1p(targets), predictions_log)
    predictions = np.expm1(predictions_log)

    predictions_path = args.predictions or (
        ROOT_DIR / "predictions" / f"{args.split}_predictions.csv"
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"Actual": targets, "Predicted": predictions}
    ).to_csv(predictions_path, index=False)

    print(f"{args.split} log1p-MSE: {log_mse:.6f}")
    print(f"Saved predictions to {predictions_path}")


if __name__ == "__main__":
    main()
