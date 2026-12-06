# Member 3 — Advanced Experiments

## Run the experiments

From the repository root, after installing requirements and downloading the dataset:

```bash
python src/download_data.py
python -m src.advanced_experiments
```

The module imports Member 1's `prepare_data()`; it does not create a separate split. It uses the agreed stratified 80/20 split and random_state=42.

## Work implemented

1. **Model comparison:** Logistic Regression, Random Forest, and Gradient Boosting compared with the required AdaBoost baseline.
2. **SMOTE:** trains each model with synthetic minority oversampling applied only to training data.
3. **Permutation importance:** shuffles each feature and measures the decrease in AdaBoost F1.
4. **PageValues ablation:** retrains the models after removing PageValues.
5. **Stratified 5-fold CV:** evaluates models across five folds of the training partition.
6. **Threshold optimization:** selects the AdaBoost threshold using out-of-fold training predictions, then evaluates that threshold once on the held-out test set.

## Outputs

Saved under `outputs/advanced_experiments/`:
- `model_comparison.csv`
- `smote_comparison.csv`
- `pagevalues_ablation.csv`
- `stratified_5fold_cv.csv`
- `permutation_importance.csv`
- `threshold_search.csv`
- `threshold_summary.json`
- `classification_reports.txt`
- `confusion_matrices.png`
- `permutation_importance.png`
- `model_comparison_f1.png`
- `all_experiment_results.csv`

## Important interpretation notes

- The baseline AdaBoost parameters match the team handoff: depth-2 decision tree, 200 estimators, learning_rate=1.0, random_state=42, SAMME.R. This requires the repository's scikit-learn version below 1.6.
- Member 1 one-hot encodes categorical columns. Ordinary SMOTE may create fractional values in one-hot columns. This is an experimental limitation; it does not mean synthetic records are literal realistic sessions. A categorical-aware resampler or class weighting can be considered as a follow-up.
- Cross-validation uses only the training partition. SMOTE is inside an imbalanced-learn pipeline, so resampling is refitted on each training fold.
- Threshold selection uses out-of-fold predictions from the training partition, never the held-out test labels.
- Permutation importance is calculated on the held-out set as a final diagnostic. Do not use it to repeatedly select features based on test performance.
- Removing PageValues measures model dependence on that feature; it does not by itself prove data leakage.
- Results are not included in advance: run the code and report the actual generated metrics. Do not invent values.

## Short oral explanation

"My responsibility was to run advanced experiments beyond the required AdaBoost model. I compared Logistic Regression, Random Forest and Gradient Boosting against AdaBoost. I tested SMOTE to study class imbalance, permutation importance to understand feature contributions, and PageValues ablation to measure the effect of removing that feature. I also used stratified five-fold cross-validation to check consistency and selected a probability threshold using out-of-fold training predictions. All headline models use the same shared split, and the test set is not used for training or threshold selection."
