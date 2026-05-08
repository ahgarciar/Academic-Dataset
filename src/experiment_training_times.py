"""Training-time comparison under the same cross-validation scheme."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sfwm import SFWMConfig, harmony_search, transform_with_weights

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def run_training_times(data_path: str, output_dir: str, n_folds: int = 5, k: int = 5, seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(data_path)
    X = dataset.iloc[:, :-1].to_numpy(dtype=float)
    y_raw = dataset.iloc[:, -1].to_numpy()
    y = LabelEncoder().fit_transform(y_raw)

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    models = [
        (
            "Logistic Regression",
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)),
        ),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)),
        ("KNN Original", KNeighborsClassifier(n_neighbors=k)),
    ]

    if XGBOOST_AVAILABLE:
        models.append(
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    objective="multi:softmax",
                    eval_metric="mlogloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
        )

    rows = []

    for model_name, model in models:
        for fold, (train_idx, _) in enumerate(cv.split(X, y), start=1):
            print(f"Running {model_name} | Fold {fold}/{n_folds}")
            X_train = X[train_idx]
            y_train = y[train_idx]

            start = time.time()
            model.fit(X_train, y_train)
            elapsed = time.time() - start

            rows.append({"model": model_name, "fold": fold, "training_time_seconds": elapsed})
            print(f"  Training time: {elapsed:.4f} s")

    for fold, (train_idx, _) in enumerate(cv.split(X, y), start=1):
        print(f"Running KNN + SFWM | Fold {fold}/{n_folds}")
        X_train = X[train_idx]
        y_train = y[train_idx]

        start = time.time()
        fold_config = SFWMConfig(seed=seed + fold)
        best_w, _ = harmony_search(X_train, y_train, fold_config)
        X_train_w = transform_with_weights(X_train, best_w)
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_w, y_train)
        elapsed = time.time() - start

        rows.append({"model": "KNN + SFWM", "fold": fold, "training_time_seconds": elapsed})
        print(f"  Training time: {elapsed:.4f} s")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output / "training_times_fold_results.csv", index=False)

    summary_df = (
        results_df.groupby("model")
        .agg(
            mean_training_time_seconds=("training_time_seconds", "mean"),
            std_training_time_seconds=("training_time_seconds", "std"),
            min_training_time_seconds=("training_time_seconds", "min"),
            max_training_time_seconds=("training_time_seconds", "max"),
        )
        .reset_index()
    )
    summary_df.to_csv(output / "training_times_summary.csv", index=False)
    print(summary_df)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_dataset.csv")
    parser.add_argument("--output", default="results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training_times(args.data, args.output, args.folds, args.k, args.seed)


if __name__ == "__main__":
    main()
