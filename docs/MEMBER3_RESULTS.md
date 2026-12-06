# Member 3 — Experiment Results

**Validation:** GitHub Actions run 1 completed successfully on 2026-12-06. The dataset download, dependency installation, experiment script, and artifact upload all passed.

## Main model comparison

Held-out test set metrics from the shared 80/20 stratified split (random_state=42):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8873 | 0.7536 | 0.4162 | 0.5363 | 0.8979 | 0.6534 |
| Random Forest | 0.9058 | 0.7714 | 0.5654 | 0.6526 | 0.9270 | 0.7494 |
| AdaBoost (baseline) | 0.8853 | 0.6401 | 0.6099 | 0.6247 | 0.8944 | 0.6405 |
| Gradient Boosting | 0.9066 | 0.7292 | 0.6414 | **0.6825** | **0.9354** | **0.7502** |

Gradient Boosting achieved the highest held-out F1 and ROC-AUC in this run. Random Forest had the highest accuracy and precision.

## SMOTE comparison (held-out test set)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8505 | 0.5147 | 0.7801 | 0.6202 |
| Random Forest | 0.8988 | 0.6912 | 0.6387 | 0.6639 |
| AdaBoost | 0.8890 | 0.6546 | 0.6152 | 0.6343 |
| Gradient Boosting | 0.8898 | 0.6329 | 0.7042 | 0.6667 |

SMOTE increased recall for Logistic Regression and Gradient Boosting, while lowering their accuracy relative to their non-SMOTE versions. It is not uniformly better across metrics.

## PageValues ablation

Removing PageValues caused a substantial decline in F1 for all four models. AdaBoost F1 decreased from 0.6247 to 0.2435; Gradient Boosting decreased from 0.6825 to 0.0630. PageValues is therefore highly influential in this dataset/model setup. This experiment alone does **not** establish data leakage or prove the feature is invalid.

## Stratified 5-fold cross-validation (training partition only)

| Model | Mean F1 | F1 standard deviation | Mean ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.4941 | 0.0340 | 0.8849 |
| Random Forest | 0.6337 | 0.0227 | 0.9268 |
| AdaBoost | 0.5926 | 0.0338 | 0.8805 |
| Gradient Boosting | **0.6514** | 0.0208 | **0.9269** |

## Threshold optimization

The best F1 threshold selected from 5-fold out-of-fold training predictions was **0.50**. This is the default threshold, so optimization did not change the AdaBoost decision threshold in this run. Test F1 at the selected threshold was 0.6343.

## Permutation importance

The most influential feature was PageValues (mean F1 decrease 0.4356), followed by Informational_Duration (0.0768), ExitRates (0.0694), Informational (0.0493), and Month_May (0.0475).

## Conclusion

Gradient Boosting was the strongest overall model by held-out F1 and ROC-AUC; Random Forest was close and had the highest accuracy and precision. SMOTE changed the precision/recall trade-off rather than improving every metric. PageValues had a very large effect on model performance. The five-fold results broadly support the Gradient Boosting and Random Forest performance observed on the test set.

**Interpretation caution:** Member 1's categorical features are one-hot encoded. Ordinary SMOTE can generate fractional values in those encoded columns; the SMOTE results should be treated as an experiment with that limitation. Threshold selection used training out-of-fold predictions only. The held-out test labels were not used to choose the threshold.
