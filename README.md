# Supervised Feature-Weighted Metric (SFWM)

This repository contains the implementation and experimental scripts for the manuscript:

**Distance-Based Supervised Metric Learning for School Dropout Risk Identification in High School Students**

## Overview

The project implements a supervised feature-weighted metric learning approach optimized with Harmony Search. The learned feature-weight vector is used to transform the feature space before evaluating a K-nearest neighbors classifier.

The corrected experimental protocol learns the SFWM metric **inside each training fold** of cross-validation. The validation fold remains unseen during metric learning, preventing information leakage.

## Repository structure

```text
.
├── data/
│   └── synthetic_dataset.csv
├── docs/
│   └── data_dictionary.md
├── results/
├── src/
│   ├── experiment_cv.py
│   ├── experiment_training_times.py
│   ├── generate_synthetic_dataset.py
│   └── sfwm.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Data availability

The original institutional student records cannot be publicly shared due to privacy and institutional restrictions. To support reproducibility, this repository includes a synthetic dataset with the same general tabular structure used by the experimental scripts.

The synthetic dataset is not intended to reproduce the exact numerical results reported in the manuscript. It is included only to demonstrate the pipeline, code execution, and experimental protocol.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

## Generate synthetic data

```bash
python src/generate_synthetic_dataset.py --output data/synthetic_dataset.csv --samples 5000 --seed 42
```

## Run leakage-free SFWM cross-validation

```bash
python src/experiment_cv.py --data data/synthetic_dataset.csv --output results --folds 5 --k 5 --seed 42
```

This creates:

- `results/sfwm_corrected_cv_results.csv`
- `results/sfwm_corrected_cv_summary.csv`
- `results/sfwm_corrected_weights_by_fold.csv`

## Run training-time comparison

```bash
python src/experiment_training_times.py --data data/synthetic_dataset.csv --output results --folds 5 --k 5 --seed 42
```

This creates:

- `results/training_times_fold_results.csv`
- `results/training_times_summary.csv`

## Notes on reproducibility

- The original dataset used in the manuscript is not included.
- The scripts are configured with a fixed random seed by default.
- The method implementation and the evaluation protocol are fully included.
- The synthetic dataset allows users to run the full pipeline without accessing private student data.
