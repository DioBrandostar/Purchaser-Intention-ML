# Online Shoppers Purchasing Intention

A three-member binary-classification project using the UCI Online Shoppers Purchasing Intention dataset (Dataset ID: 468). The target `Revenue` indicates whether a shopping session resulted in a purchase.

## Dataset

- Source: [UCI Machine Learning Repository — Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention)
- Original data: 12,330 sessions, 17 predictors, and the `Revenue` target (18 columns total).
- The raw CSV is downloaded locally and is not committed to Git.

## Project structure

```text
.
├── data/                  # Local dataset (not committed)
├── docs/
│   └── TEAM_HANDOFF.md    # Full member responsibilities and shared rules
├── notebooks/             # EDA and experiments
├── src/
│   ├── download_data.py
│   ├── eda.py
│   └── preprocessing.py
├── outputs/
│   ├── eda/               # EDA figures and summary
│   └── splits/            # Shared train/test row indices and metadata
├── report/                # Final report
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.10–3.12:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download and inspect the data

Run from the repository root:

```powershell
python src/download_data.py
python src/eda.py
```

The dataset is saved to `data/online_shoppers_intention.csv`; EDA outputs are written to `outputs/eda/`.

## Shared preprocessing and split

All members must use `src/preprocessing.py` and its `prepare_data()` function. The agreed pipeline removes exact duplicate rows, performs a stratified 80/20 split with `random_state=42`, and one-hot encodes categorical columns using an encoder fitted on training data only.

Generate the shareable split artifacts:

```powershell
python -c "import pandas as pd; from src.preprocessing import prepare_data, export_split_indices; df=pd.read_csv('data/online_shoppers_intention.csv'); p=prepare_data(df); export_split_indices(p); print('Original:',p.original_rows,'Cleaned:',p.cleaned_rows,'Duplicates removed:',p.duplicates_removed,'Train:',p.X_train.shape,'Test:',p.X_test.shape)"
```

This writes `outputs/splits/train_indices.csv`, `test_indices.csv`, and `split_metadata.json`. The indices refer to rows in the original CSV. Everyone must use the same source CSV and preprocessing code.

**Keep the test set untouched during model development.** Fit scaling, feature selection, encoding, and resampling on training data only. SMOTE must never be applied to validation or test data.

## Team branches

- `main`: integrated, reviewed project.
- `feature/data-preprocessing`: Member 1 — acquisition, EDA, preprocessing.
- `feature/adaboost-evaluation`: Member 2 — required AdaBoost and evaluation.
- `feature/advanced-experiments`: Member 3 — model comparisons and advanced experiments.

See [docs/TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md) for exact responsibilities, starter code, metrics, experiment rules, and the agreed preprocessing contract.

## Reproducibility

Shared split: stratified 80/20, `random_state=42`. The preprocessing module records duplicate counts and can export the original row indices and split metadata. Model-specific seeds and parameters must also be recorded.

## License

Add the license required by your course or team before distributing the project.
