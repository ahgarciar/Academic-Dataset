"""Generate a synthetic dataset with the same general structure as the study data.

The generated data are not real student records and are provided only to allow
users to execute the experimental scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    sem = rng.integers(1, 7, n_samples)
    shf = rng.integers(0, 2, n_samples)
    age = np.clip(rng.normal(17.5, 1.2, n_samples).round(), 15, 23).astype(int)
    sex = rng.integers(0, 2, n_samples)
    is_reg = rng.binomial(1, 0.82, n_samples)
    is_reen = rng.binomial(1, 0.18, n_samples)
    attendance = np.clip(rng.normal(84, 12, n_samples), 0, 100).round(2)

    academic_signal = (
        0.35 * attendance
        + 5.0 * is_reg
        - 4.0 * is_reen
        + rng.normal(0, 8, n_samples)
    )
    pg1 = np.clip(academic_signal / 10 + rng.normal(1.5, 1.3, n_samples), 0, 10).round(1)
    pg2 = np.clip(0.65 * pg1 + rng.normal(2.2, 1.2, n_samples), 0, 10).round(1)
    pg3 = np.clip(0.70 * pg2 + rng.normal(2.0, 1.1, n_samples), 0, 10).round(1)

    final_score = np.clip(0.25 * pg1 + 0.30 * pg2 + 0.45 * pg3 + rng.normal(0, 0.8, n_samples), 0, 10)
    fg = np.clip(np.rint(final_score), 5, 10).astype(int)

    careers = rng.choice(["ELT", "PROG", "LOG", "HRM", "AM"], size=n_samples)
    departments = rng.choice(["ENG", "ST", "MAT", "LOG", "PROG", "SS"], size=n_samples)

    df = pd.DataFrame(
        {
            "SHF": shf,
            "SEM": sem,
            "PG-1": pg1,
            "PG-2": pg2,
            "PG-3": pg3,
            "SEX": sex,
            "IS_REG": is_reg,
            "IS_REEN": is_reen,
            "ATT_PCT": attendance,
            "AGE": age,
        }
    )

    for c in ["ELT", "PROG", "LOG", "HRM", "AM"]:
        df[f"TCAR_{c}"] = (careers == c).astype(int)

    for d in ["ENG", "ST", "MAT", "LOG", "PROG", "SS"]:
        df[f"AD_{d}"] = (departments == d).astype(int)

    df["FG"] = fg
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_dataset.csv")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(args.samples, args.seed)
    df.to_csv(output, index=False)
    print(f"Synthetic dataset saved to {output} ({len(df)} rows).")


if __name__ == "__main__":
    main()
