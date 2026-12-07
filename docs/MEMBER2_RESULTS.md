# Member 2 — AdaBoost Results

**Status:** complete, awaiting team review. All values come from Member 2's local run on the real dataset (`run_timestamp_utc` 2026-12-07T00:09:03+00:00) and the files in `outputs/adaboost/`. No synthetic data is used.

Code: `src/adaboost_evaluation.py`. Run instructions: `docs/MEMBER2_GUIDE.md`. Outputs: `outputs/adaboost/`.

## Experimental setup

| Item | Value |
|---|---|
| Data | UCI Online Shoppers Purchasing Intention (ID 468), `data/online_shoppers_intention.csv` |
| Data file SHA-256 | `170b9d87aa8a31e288aa8f1850ebb539cb56755a0fe16220165ad97da2aa6d3b` |
| Preprocessing | Shared `prepare_data()` with default arguments, unchanged |
| Original rows | 12,330 |
| Exact duplicates removed | 125 (first occurrence kept) |
| Cleaned rows | 12,205 |
| Split | Stratified 80/20, `random_state=42` |
| Train rows | 9,764 (8,238 no purchase; 1,526 purchase = 15.63%) |
| Test rows | 2,441 (2,059 no purchase; 382 purchase = 15.65%) |
| Encoded features | 73 (as returned by the shared preprocessing), from 17 original predictors |
| Imbalance handling | None. Evaluated on the original test class distribution |
| Tuning | None. The test set was used once, for this final evaluation |
| Decision rule | `model.predict()` (default; equivalent to a 0.5 probability threshold) |

`TrafficType` contributes 19 encoded columns rather than 20 because `TrafficType_12` does not appear in the training partition. The encoder is fitted on training rows only, with `handle_unknown="ignore"`, as agreed.

The model is the required specification from `docs/TEAM_HANDOFF.md`, section 5:

```python
AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
    n_estimators=200,
    learning_rate=1.0,
    algorithm="SAMME.R",
    random_state=42,
)
```

All 200 estimators were fitted. The base trees use the scikit-learn defaults for every other parameter (`criterion="gini"`, `splitter="best"`, `min_samples_leaf=1`, `class_weight=None`). The full parameter list is in `run_metadata.json`.

## Held-out test metrics

| Metric | Value |
|---|---:|
| Accuracy | 0.8853 |
| Precision (purchase) | 0.6401 |
| Recall (purchase) | 0.6099 |
| F1 (purchase) | 0.6247 |
| Macro F1 | 0.7785 |
| Weighted F1 | 0.8842 |
| Cohen's kappa | 0.5570 |
| ROC-AUC | 0.8944 |
| PR-AUC (average precision) | 0.6405 |

Full-precision values are in `outputs/adaboost/metrics.json`.

### Classification report

From `outputs/adaboost/classification_report.txt`:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No purchase (0) | 0.9283 | 0.9364 | 0.9323 | 2,059 |
| Purchase (1) | 0.6401 | 0.6099 | 0.6247 | 382 |
| Macro average | 0.7842 | 0.7732 | 0.7785 | 2,441 |
| Weighted average | 0.8832 | 0.8853 | 0.8842 | 2,441 |
| Accuracy | | | 0.8853 | 2,441 |

**Verification:**
- Every value in the report was recalculated independently from the confusion matrix (TN=1,928, FP=131, FN=149, TP=233). All of them agree.
- All nine metrics in `metrics.json` were recalculated from the 2,441 rows of `test_predictions.csv` and match exactly.
- The same predictions reproduce `confusion_matrix.csv` and the confusion matrix in `metrics.json`.

### Interpretation

- **Accuracy needs context.** Predicting "no purchase" for every session would already score 2,059 / 2,441 = 0.8435. AdaBoost's 0.8853 is about 4.2 percentage points higher, so accuracy alone overstates how well the model performs on purchases.
- **Purchase class:** precision 0.6401 and recall 0.6099 are close to each other. About 64% of predicted purchases were real purchases, and the model found about 61% of actual purchases.
- **Macro vs weighted F1:** weighted F1 (0.8842) is dominated by the majority class (F1 0.9323). Macro F1 (0.7785) gives both classes equal weight and is pulled down by the purchase class (F1 0.6247). The gap between the two reflects the class imbalance.
- **Cohen's kappa:** 0.5570 means agreement well beyond what chance would give for this class distribution. It falls in the range conventionally described as moderate agreement (0.41–0.60).
- **ROC-AUC:** 0.8944 shows that the model generally ranks purchasing sessions above non-purchasing ones, regardless of threshold.
- **PR-AUC:** a random model would score about the purchase base rate (0.1565). The model's 0.6405 is roughly four times higher. This is the more informative ranking metric for the minority class.
- **Predicted probabilities:** these range only from 0.3122 to 0.5733 across the test set. AdaBoost's probability outputs are concentrated around 0.5 and should be read as ranking scores, not as calibrated purchase probabilities. ROC-AUC and PR-AUC depend only on the ranking, so they are unaffected.

## Confusion matrix

From `outputs/adaboost/confusion_matrix.csv`:

| | Predicted: no purchase | Predicted: purchase |
|---|---:|---:|
| **Actual: no purchase** | TN = 1,928 | FP = 131 |
| **Actual: purchase** | FN = 149 | TP = 233 |

- **Purchases predicted:** 364 sessions, of which 233 were real purchases.
- **False positives:** 131 non-purchasers were flagged, 6.4% of the 2,059 non-purchasing sessions.
- **False negatives:** 149 purchases were missed, 39.0% of the 382 purchasing sessions. These missed buyers are the main weakness at the default threshold.

Figure: `outputs/adaboost/figures/confusion_matrix.png` (counts and row-normalised panels). ROC and precision–recall curves: `figures/roc_curve.png`, `figures/pr_curve.png`.

## Feature importance

Impurity-based importance from `outputs/adaboost/feature_importance_grouped.csv`, summed over each original predictor's encoded columns. The values sum to 1.

| Rank | Original feature | Importance | Encoded columns |
|---:|---|---:|---:|
| 1 | ProductRelated_Duration | 0.1698 | 1 |
| 2 | ExitRates | 0.1379 | 1 |
| 3 | PageValues | 0.1231 | 1 |
| 4 | ProductRelated | 0.0920 | 1 |
| 5 | Administrative_Duration | 0.0834 | 1 |
| 6 | BounceRates | 0.0665 | 1 |
| 7 | Informational_Duration | 0.0585 | 1 |
| 8 | Month | 0.0584 | 10 |
| 9 | TrafficType | 0.0471 | 19 |
| 10 | Administrative | 0.0422 | 1 |
| 11 | Browser | 0.0362 | 13 |
| 12 | Region | 0.0327 | 9 |
| 13 | Informational | 0.0179 | 1 |
| 14 | OperatingSystems | 0.0158 | 8 |
| 15 | VisitorType | 0.0076 | 3 |
| 16 | SpecialDay | 0.0057 | 1 |
| 17 | Weekend | 0.0051 | 1 |

Figures: `figures/feature_importance_grouped.png` (grouped) and `figures/feature_importance_top15.png` (encoded columns). The per-column ranking is in `feature_importance.csv`.

### Interpretation

- **Session behaviour dominates.** The seven highest-ranked predictors are all single numeric session-behaviour features. Together they account for 73.1% of total importance.
- **Top three:** time on product pages (`ProductRelated_Duration`, 0.1698), exit rate (`ExitRates`, 0.1379) and page value (`PageValues`, 0.1231) account for 43.1%.
- **Calendar and technical categories matter less.** The six one-hot categorical predictors together account for 19.8%.
  - `Month` is the most important of them (0.0584). Its weight is spread over 10 columns; the strongest are `Month_May` (0.0125), `Month_Nov` (0.0113) and `Month_Oct` (0.0100).
  - `TrafficType`, `Browser` and `Region` each total between 0.03 and 0.05, but over 9–19 columns each. No single column from these groups exceeds 0.011.
- **Unused columns:** 14 of the 73 encoded columns have zero importance, meaning they were never used in a split. These are 6 `TrafficType`, 4 `OperatingSystems`, 3 `Browser` and 1 `Region` columns.
- **Weakest predictors:** `VisitorType`, `SpecialDay` and `Weekend` each contribute less than 1%.

### Caveat (impurity-based importance)

- These are `AdaBoostClassifier.feature_importances_`: the weighted average of the Gini importances of the 200 depth-2 trees, computed on training data.
- Impurity-based importance favours continuous features and features with many possible split points. Part of the advantage the numeric duration and rate features show here may come from that bias. The ranking describes what the model used to split, not what causes a purchase, and it is not an unbiased measure of how much test performance depends on each feature.
- Correlated features can share or take importance from each other. For example, page counts and their durations are related.
- In the grouped table, a categorical predictor's importance is the sum of its one-hot columns. A group with many columns (for example `TrafficType`, 19 columns) can accumulate importance partly because it has more columns. Its total should not be read as equivalent to a single numeric feature's score.
- Permutation importance is Member 3's experiment and is not part of this report.

## Consistency with Member 3

Member 3's "AdaBoost (baseline)" row in `docs/MEMBER3_RESULTS.md` uses the same specification and shared split. It matches these results to four decimal places on every metric it reports:

| Metric | Member 2 | Member 3 baseline |
|---|---:|---:|
| Accuracy | 0.8853 | 0.8853 |
| Precision | 0.6401 | 0.6401 |
| Recall | 0.6099 | 0.6099 |
| F1 | 0.6247 | 0.6247 |
| ROC-AUC | 0.8944 | 0.8944 |
| PR-AUC | 0.6405 | 0.6405 |

This confirms that both members used the same data, preprocessing, split and AdaBoost configuration.

## Environment and warnings

From `outputs/adaboost/run_metadata.json`:

| Item | Value |
|---|---|
| Python | 3.12.3 |
| Platform | Linux-7.0.0-43-generic-x86_64-with-glibc2.39 |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.5.2 |
| imbalanced-learn | 0.12.4 (installed; not used by Member 2) |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 (installed; not used by Member 2) |
| ucimlrepo | 0.0.7 |
| Git commit | Not recorded (`null`; the run could not read a commit hash) |
| Run timestamp (UTC) | 2026-12-07T00:09:03+00:00 |

All versions fall within the ranges in `requirements.txt`, and Python 3.12.3 is within the agreed 3.10–3.12 range.

**Warning recorded:** `FutureWarning: The SAMME.R algorithm (the default) is deprecated and will be removed in 1.6. Use the SAMME algorithm to circumvent this warning.`

This warning is expected under scikit-learn 1.5.2. `requirements.txt` pins scikit-learn below 1.6 so that the agreed `SAMME.R` specification still runs. The warning was not suppressed, and the algorithm was not changed. Switching to `SAMME` would require team agreement, as stated in the handoff.

## Conclusion

On the shared held-out test set, the required AdaBoost model reached:
- accuracy 0.8853 (against a 0.8435 majority-class baseline)
- purchase-class F1 0.6247
- macro F1 0.7785
- Cohen's kappa 0.5570
- ROC-AUC 0.8944
- PR-AUC 0.6405 (against a 0.1565 base rate)

It identifies about 61% of purchasing sessions, with about 64% precision. Missed purchases (149) are its main error type at the default threshold.

Its impurity-based importance is concentrated in numeric session-behaviour features, led by `ProductRelated_Duration`, `ExitRates` and `PageValues`. This importance measure has the biases noted above.

The results reproduce Member 3's AdaBoost baseline at four decimal places, which confirms that both members used the same shared pipeline.
