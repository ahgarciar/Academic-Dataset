"""Leakage-free cross-validation experiment for KNN + SFWM.

The SFWM feature-weight vector is learned independently inside each training
fold. The validation fold remains unseen during metric learning.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from sfwm import SFWMConfig, harmony_search, transform_with_weights


def run_cv(data_path: str, output_dir: str, n_folds: int = 5, k: int = 5, seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(data_path)
    X = dataset.iloc[:, :-1].to_numpy(dtype=float)
    y = dataset.iloc[:, -1].to_numpy()
    feature_names = dataset.columns[:-1]

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    results = []
    weights = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        print(f"Fold {fold}/{n_folds}")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        start = time.time()

        fold_config = SFWMConfig(seed=seed + fold)
        best_w, best_fit = harmony_search(X_train, y_train, fold_config)

        X_train_w = transform_with_weights(X_train, best_w)
        X_test_w = transform_with_weights(X_test, best_w)

        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train_w, y_train)
        y_pred = model.predict(X_test_w)
        acc = accuracy_score(y_test, y_pred)
        elapsed = time.time() - start

        results.append({"fold": fold, "accuracy": acc, "fitness": best_fit, "time_seconds": elapsed})
        weights.append(best_w)

        print(f"  Accuracy: {acc:.6f}")
        print(f"  Time: {elapsed:.2f} seconds")

    results_df = pd.DataFrame(results)
    weights_df = pd.DataFrame(weights, columns=feature_names)
    weights_df.insert(0, "fold", range(1, n_folds + 1))

    results_df.to_csv(output / "sfwm_corrected_cv_results.csv", index=False)
    weights_df.to_csv(output / "sfwm_corrected_weights_by_fold.csv", index=False)

    summary = {
        "mean_accuracy": results_df["accuracy"].mean(),
        "std_accuracy": results_df["accuracy"].std(),
        "min_accuracy": results_df["accuracy"].min(),
        "max_accuracy": results_df["accuracy"].max(),
        "range_accuracy": results_df["accuracy"].max() - results_df["accuracy"].min(),
        "mean_time_seconds": results_df["time_seconds"].mean(),
    }
    pd.DataFrame([summary]).to_csv(output / "sfwm_corrected_cv_summary.csv", index=False)
    print("Summary:", summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_dataset.csv")
    parser.add_argument("--output", default="results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_cv(args.data, args.output, args.folds, args.k, args.seed)


if __name__ == "__main__":
    main()
