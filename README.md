# Online Shoppers Purchasing Intention

A binary-classification machine learning project using the UCI Online Shoppers Purchasing Intention dataset (Dataset ID: 468).

## Project objective

Predict whether an online shopping session will result in a purchase (the `Revenue` target).

## Dataset

- Source: [UCI Machine Learning Repository — Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention)
- Dataset ID: 468
- Observations: 12,330 sessions
- Features: 17 predictors
- Target: `Revenue`

The raw dataset is not committed to this repository. Follow the acquisition instructions below to download it locally.

## Project structure

```text
.
├── data/                  # Local dataset files (not committed)
├── notebooks/             # EDA and experiments
├── src/                   # Reusable project code
├── outputs/
│   └── eda/               # EDA figures and summaries
├── report/                # Final report and manuscript
├── requirements.txt
└── README.md
```

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download the dataset

From the repository root:

```bash
python src/download_data.py
```

This downloads the dataset through the `ucimlrepo` package and saves it to `data/online_shoppers_intention.csv`.

## Team workflow

- `main`: integrated, reviewed project
- `feature/data-preprocessing`: Member 1 — acquisition, EDA, preprocessing
- `feature/adaboost-evaluation`: Member 2 — required AdaBoost model and evaluation
- `feature/advanced-experiments`: Member 3 — model comparisons and additional experiments

Coordinate shared preprocessing and split definitions before model development. Fit all learned preprocessing steps using training data only. Keep the held-out test set untouched until final evaluation.

## Reproducibility

The agreed initial split is stratified, with 20% held out for testing and `random_state=42`. The exact split indices and preprocessing interface will be documented in the shared preprocessing module.

## License

Add the license required by your course or team before distributing the project.
