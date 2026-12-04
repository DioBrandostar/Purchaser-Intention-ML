# Team Handoff: Online Shoppers Purchasing Intention

This document is the shared implementation contract for all three members. Read it before training models.

## 1. Repository and branches

Repository: https://github.com/DioBrandostar/Purchaser-Intention-ML

- `main`: integrated, reviewed work.
- `feature/data-preprocessing`: Member 1 — acquisition, EDA, shared preprocessing.
- `feature/adaboost-evaluation`: Member 2 — required AdaBoost model and evaluation.
- `feature/advanced-experiments`: Member 3 — model comparisons and additional experiments.

Work on your assigned branch. Pull the latest changes before starting, commit only your work, and open a pull request into `main` when ready. Do not merge directly into `main` without team review.

## 2. Environment and dataset

Use Python 3.10–3.12 for the shared dependency range.

```powershell
git clone https://github.com/DioBrandostar/Purchaser-Intention-ML.git
cd Purchaser-Intention-ML
git checkout <your-assigned-branch>
git pull origin <your-assigned-branch>

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the same UCI dataset (ID 468) from the repository root:

```powershell
python src/download_data.py
```

Expected local file: `data/online_shoppers_intention.csv`  
Expected original shape: 12,330 rows × 18 columns (17 predictors and `Revenue`).

The raw dataset is intentionally excluded from Git. Each member should download it using the script; do not commit the CSV.

## 3. Shared preprocessing — mandatory

Do not write separate cleaning or train/test split code. Import the common implementation:

```python
import pandas as pd
from src.preprocessing import prepare_data, export_split_indices

df = pd.read_csv("data/online_shoppers_intention.csv")
prepared = prepare_data(df)

X_train = prepared.X_train
X_test = prepared.X_test
y_train = prepared.y_train
y_test = prepared.y_test
```

Current agreed rules:

- Target: `Revenue` (binary; `True`/1 means a purchase).
- Remove exact duplicate rows before splitting, keeping the first occurrence.
- Stratified 80/20 train/test split, `random_state=42`.
- One-hot encode `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, and `VisitorType`.
- Fit the encoder on training rows only; transform test rows with the fitted encoder.
- `Weekend` remains a binary 0/1 feature.
- All other numeric predictors remain numeric. Do not standardize globally in this shared function; models that need scaling must fit it inside a training-only Pipeline.
- The resulting train and test matrices have the same 73 feature columns.

For a reproducible handoff, Member 1 should generate the split artifacts after downloading the CSV:

```powershell
python -c "import pandas as pd; from src.preprocessing import prepare_data, export_split_indices; df=pd.read_csv('data/online_shoppers_intention.csv'); p=prepare_data(df); export_split_indices(p); print('Original:',p.original_rows,'Cleaned:',p.cleaned_rows,'Duplicates removed:',p.duplicates_removed,'Train:',p.X_train.shape,'Test:',p.X_test.shape)"
```

This creates `outputs/splits/train_indices.csv`, `test_indices.csv`, and `split_metadata.json`. These indices refer to zero-based row indices in the original CSV as loaded by pandas. Share the generated files with the team (or commit them if the team agrees). Everyone must use the same raw CSV version and preprocessing code. Running `prepare_data()` with the defaults recreates the same split.

**Important:** do not use the held-out test set for model selection, feature selection, threshold tuning, SMOTE, scaling fit, or hyperparameter tuning. Keep it untouched until final evaluation.

## 4. Member 1 — acquisition, EDA, preprocessing

Deliverables:
- Dataset acquisition script and reproducible local data instructions.
- EDA summary and figures under `outputs/eda/`.
- Shared preprocessing implementation and split artifacts.
- A short report describing missing values, duplicates, class balance, feature distributions, and preprocessing choices.

Observed dataset findings from the current EDA run:
- 12,330 rows and 18 columns; no missing values.
- 125 exact duplicate rows; no predictor groups with conflicting `Revenue` labels were found.
- `Revenue=False`: 10,422 (84.53%); `Revenue=True`: 1,908 (15.47%).
- Several count/duration variables and `PageValues` are right-skewed. `PageValues` is zero for at least 75% of observations and may be highly informative; Member 3 will test its contribution with an ablation.
- `OperatingSystems`, `Browser`, `Region`, and `TrafficType` are category codes, not continuous measurements; they are one-hot encoded.

Duplicate policy note: duplicate rows are not automatically erroneous; they may represent repeated sessions. We remove exact duplicates to prevent identical records from crossing the train/test boundary. Report this as a deliberate evaluation choice, not as proof that the rows are invalid.

## 5. Member 2 — required AdaBoost and evaluation

Use the common `prepared` object above. Required model specification:

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

base_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
model = AdaBoostClassifier(
    estimator=base_tree,
    n_estimators=200,
    learning_rate=1.0,
    algorithm="SAMME.R",
    random_state=42,
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

The dependency is pinned below scikit-learn 1.6 so `SAMME.R` remains available. If the course specification explicitly requires a different AdaBoost variant, agree on it with the team and document the exact estimator settings rather than silently changing them.

Report at minimum:
- Confusion matrix.
- Classification report (precision, recall, F1 per class).
- Accuracy, macro F1, weighted F1, and Cohen's kappa.
- Any additional metrics required by the assignment; ROC-AUC and average precision/PR-AUC are useful if predicted probabilities are available.
- Feature importance, with a clear note that impurity-based importance can be biased toward some feature types.

Do not rebalance the test set. Evaluate on the original held-out class distribution.

## 6. Member 3 — comparisons and advanced experiments

Use the exact same shared train/test split for all headline comparisons.

Suggested experiments:
1. Compare Logistic Regression, Random Forest, and Gradient Boosting against the required AdaBoost baseline.
2. For Logistic Regression, use a `Pipeline` containing a scaler fitted only on training folds/data. Scaling is generally unnecessary for tree-based models.
3. Evaluate SMOTE only as a training-time experiment. Put SMOTE inside an imbalanced-learn Pipeline so it is applied separately within each training fold; never resample validation or test data.
4. Run 5-fold `StratifiedKFold` cross-validation on the training partition only. Keep the final test set out of CV and model selection.
5. Perform a `PageValues` ablation by training/evaluating otherwise identical models with and without that feature.
6. Calculate permutation importance on validation data or after model selection; avoid using the test set repeatedly to choose features.
7. If optimizing a classification threshold, choose it using a validation split or out-of-fold predictions from the training partition. Do not optimize it on `y_test`.

For every experiment, state the split, preprocessing, random seeds, model parameters, metric, and whether imbalance handling was used. Keep a results table with mean and standard deviation for cross-validation metrics.

## 7. Shared rules and final integration

- All members use the same target definition, duplicate policy, split, and encoded feature matrix.
- Fit every learned transformation on training data only. This includes encoders, scalers, feature selectors, and resampling.
- Do not compare models evaluated on different test sets.
- Do not repeatedly inspect test metrics while tuning. Use validation/CV on the training partition, then evaluate the selected model once on the held-out test set.
- Save code, plots, tables, and concise explanations; do not commit virtual environments or raw data.
- Before merging, confirm scripts run from the repository root and record dependency versions and random seeds.
