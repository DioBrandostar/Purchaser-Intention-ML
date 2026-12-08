# Online Shoppers Purchasing Intention
# GUI Feature Guide

**Application:** Online Shoppers ML Analytics Platform  
**Interface:** Streamlit Web Application  
**Project:** Online Shoppers Purchasing Intention  
**Documentation:** GUI Features, User Guide, and Project Discussion Reference

---

# 1. Introduction

## 1.1 What is this application?

The Online Shoppers ML Analytics Platform is a graphical user interface (GUI) developed to present and explore the results of a machine-learning project.

The project investigates whether a visitor to an online shopping website will complete a purchase during a browsing session.

The application brings together several stages of the machine-learning workflow:

- Dataset exploration and statistical analysis.
- Data preprocessing.
- Machine-learning model evaluation.
- Comparison between classification algorithms.
- Experiments involving class imbalance.
- Feature importance analysis.
- Cross-validation.
- Classification threshold optimization.

Instead of requiring users to execute individual Python scripts or manually inspect CSV files, the GUI provides a centralized interface where they can navigate through the project, view results, interact with charts, and execute the complete pipeline.

## 1.2 Who is the application intended for?

The application serves two main purposes.

**For general users:**

It makes the machine-learning project understandable without requiring knowledge of Python programming or the internal implementation of machine-learning algorithms.

**For project evaluators and developers:**

It provides an organized way to demonstrate the dataset, explain the methodology, inspect model performance, and discuss experimental findings.

## 1.3 What does the application actually do?

The application has two main responsibilities:

1. **Execute the machine-learning workflow:** The user can launch the complete project pipeline from the interface.
2. **Present and explore generated results:** The application reads previously generated outputs and presents them through metrics, tables, charts, and visualizations.

An important distinction is that most interactive elements explore existing experiment results. Changing a chart metric or moving a slider does not automatically train a new machine-learning model.

---

# 2. Accessing the Application

## 2.1 Requirements

The application runs locally on the computer using:

- Python.
- Streamlit.
- Pandas.
- The project's installed machine-learning dependencies.
- The project dataset and generated output files.

The application is designed to run inside the project's existing Python virtual environment.

## 2.2 Launching the application

Open PowerShell or the VS Code terminal.

Navigate to the project directory:

```powershell
cd C:\Users\User\Project-14-Online-Shoppers\Purchaser-Intention-ML
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the application:

```powershell
streamlit run app.py
```

Streamlit starts a local web server and opens the application in the browser.

The application does not require deployment to an external website for normal local use.

## 2.3 Navigation

The sidebar contains five main sections:

1. Dashboard
2. Run Pipeline
3. Exploratory Data Analysis
4. Model Evaluation
5. Advanced Experiments

Selecting a section changes the main content displayed in the application.

The sidebar remains available for navigating between sections.

---

# 3. Visual Design and User Interface

The application uses a custom visual theme designed to make information easier to read.

## 3.1 Main visual theme

The interface uses:

- A light background for the main content.
- A dark navy sidebar.
- Teal buttons and chart accents.
- Dark metric cards with light-colored text.
- White content cards with subtle borders.
- Consistent spacing between sections.

The design separates navigation, numerical information, visualizations, and detailed reports.

## 3.2 Responsive layout

The application uses Streamlit's wide layout.

Columns are used to organize related information side by side. For example, ROC and Precision-Recall curves are displayed together.

The dashboard's custom metric cards also adjust their column layout for narrower screens.

## 3.3 Interactive elements

Depending on the section, users can interact with:

- Sidebar navigation.
- Buttons.
- Metric-selection dropdowns.
- Sliders.
- Expandable information panels.
- Scrollable data tables.

These elements make the application more convenient than viewing static screenshots or manually opening result files.

---

# 4. Dashboard

## 4.1 Purpose

The Dashboard is the starting page of the application.

It provides an overview of the project, introduces the machine-learning workflow, and presents basic information about the dataset.

It is designed to answer three questions:

1. What is this project about?
2. What are its main components?
3. What dataset is being used?

## 4.2 Project introduction

At the top of the page, a prominent banner displays the project name:

**Online Shoppers Purchasing Intention**

The introduction explains that the project investigates customer purchasing behaviour through:

- Data analysis.
- Predictive modelling.
- Advanced experiments.

This gives visitors immediate context before they explore the technical sections.

## 4.3 Project Workflow

The dashboard divides the workflow into two main categories.

### A. Data Processing

This section introduces the steps involved in preparing the dataset:

**Dataset acquisition**

Obtaining the original online shopping dataset.

**Exploratory data analysis**

Investigating the dataset's structure, distributions, statistical properties, and potential issues.

**Duplicate removal**

Removing repeated records to prevent identical observations from unnecessarily influencing the analysis and model training.

**One-hot encoding**

Converting categorical variables into numerical columns so that machine-learning algorithms can process them.

**Stratified train/test split**

Dividing the dataset into training and testing subsets while maintaining approximately the same purchasing-class proportions in both subsets.

### B. Machine Learning

This section introduces the four classification algorithms used in the project:

- Logistic Regression.
- Random Forest.
- AdaBoost.
- Gradient Boosting.

It also introduces additional experiments involving SMOTE and other evaluation techniques.

## 4.4 Dataset Metrics

The dashboard reads the original dataset directly from:

`data/online_shoppers_intention.csv`

It calculates and displays four important pieces of information.

### Total Records

The total number of observations in the original dataset.

An observation represents one browsing session.

For this project, the dataset contains:

**12,330 records.**

### Input Features

The number of independent variables used to describe each browsing session.

The dataset has 18 columns in total:

- 17 input features.
- 1 target variable.

The target variable is not counted as an input feature.

### Purchase Rate

The percentage of browsing sessions where the visitor completed a purchase.

It is calculated using the average of the Boolean Revenue column, multiplied by 100.

The original dataset has a purchase rate of approximately:

**15.47%.**

This reveals an important characteristic of the dataset: purchasing sessions are much less common than non-purchasing sessions.

### Target Variable

The dashboard identifies the target variable as:

**Revenue**

Revenue indicates whether a browsing session resulted in a purchase:

- `True`: The visitor completed a purchase.
- `False`: The visitor did not complete a purchase.

The application is therefore addressing a binary classification problem.

## 4.5 Dataset Preview

The dashboard displays the first ten rows of the original dataset.

This allows users to see actual examples of the information collected for each browsing session.

The preview includes variables such as:

- Administrative.
- Informational.
- ProductRelated.
- ProductRelated_Duration.
- BounceRates.
- ExitRates.
- PageValues.
- Month.
- VisitorType.
- Weekend.
- Revenue.

The purpose is to familiarize users with the dataset before examining its statistical properties.

## 4.6 Project Components

At the bottom of the dashboard, the project components are presented again in two categories:

- Data Processing.
- Machine Learning.

This reinforces the relationship between the preparation stage and the predictive modelling stage.

---

# 5. Run Pipeline

## 5.1 Purpose

The Run Pipeline page allows users to execute the complete machine-learning workflow through a single button.

Normally, a developer would need to open a terminal and manually execute the project runner.

This page provides a graphical alternative.

## 5.2 Pipeline stages

The application presents five pipeline stages.

### Stage 1: Dataset Download

The pipeline checks whether the dataset is already available.

If the dataset exists, downloading is skipped.

If it does not exist, the dataset acquisition process is executed.

This prevents unnecessary downloads when the data is already available locally.

### Stage 2: Exploratory Data Analysis

The EDA module examines the original dataset.

It produces statistical summaries and visualizations that help identify:

- The dataset's structure.
- Feature distributions.
- Relationships between numerical variables.
- Missing values.
- Duplicate observations.
- The distribution of the target variable.

The generated results are saved in:

`outputs/eda/`

### Stage 3: Shared Preprocessing

The preprocessing module prepares the data for machine learning.

The project performs the following operations:

1. Removes exact duplicate records.
2. Separates the input features from the target variable.
3. Splits the dataset into training and testing subsets.
4. Uses stratification to preserve the target-class proportions.
5. Converts categorical features using one-hot encoding.

The resulting dataset contains 73 encoded features.

The shared split is important because all team members and model experiments should use the same data partition when making comparisons.

The generated split indices are saved in:

`outputs/splits/`

### Stage 4: AdaBoost Evaluation

The AdaBoost module trains and evaluates the project's designated AdaBoost classifier.

It generates:

- Classification metrics.
- A classification report.
- A confusion matrix.
- ROC and Precision-Recall curves.
- Feature importance results.
- Test-set predictions.

The results are saved in:

`outputs/adaboost/`

### Stage 5: Advanced Experiments

The advanced experiments module investigates additional aspects of model performance.

These experiments include:

- Baseline model comparisons.
- SMOTE.
- PageValues ablation.
- Stratified five-fold cross-validation.
- Threshold optimization.
- Permutation feature importance.

The results are saved in:

`outputs/advanced_experiments/`

## 5.3 Running the pipeline

The page contains a button:

**Run Entire Pipeline**

When clicked, the application launches:

```python
python run_project.py
```

It uses the same Python interpreter running the Streamlit application, helping ensure that the project's virtual environment is used.

## 5.4 Live execution logs

During execution, the application displays the latest pipeline output.

This allows users to observe:

- Which stage is currently running.
- Messages generated by the individual scripts.
- Completion messages.
- Errors, if a stage fails.

The application displays the most recent 80 log lines.

## 5.5 Progress indicator

A progress bar tracks completed pipeline stages.

The application accounts for the dataset download stage when the dataset is missing.

When the dataset already exists, downloading is skipped.

## 5.6 Execution status

The application uses a status indicator to communicate the pipeline's progress.

Possible outcomes include:

- Running.
- Successfully completed.
- Failed.

If the pipeline exits successfully, the application displays a success message.

If it exits with a non-zero error code, the application reports the failure.

## 5.7 Why is this feature useful?

The pipeline runner makes the project easier to demonstrate and reproduce.

Instead of manually running several scripts in a particular order, a user can execute the workflow from one interface.

It also makes the execution process more transparent because the user can see the logs and completion status.

**Important:** Running the pipeline executes the actual Python project scripts. The other GUI pages primarily read the results those scripts generate.

---

# 6. Exploratory Data Analysis (EDA)

## 6.1 Purpose

Exploratory Data Analysis is the process of examining a dataset before training machine-learning models.

Its purpose is to understand the available information, identify potential problems, and discover patterns that may influence the modelling process.

The EDA page presents the visualizations and statistical report generated by the project's EDA module.

The results are loaded from:

`outputs/eda/`

## 6.2 Revenue Distribution

The Revenue Distribution section displays:

`revenue_distribution.png`

This visualization shows the distribution of purchasing and non-purchasing sessions.

The target variable has two possible classes:

- Revenue = False.
- Revenue = True.

The original dataset contains:

| Class | Records | Proportion |
|---|---:|---:|
| No purchase | 10,422 | 84.53% |
| Purchase | 1,908 | 15.47% |
| Total | 12,330 | 100% |

### Why is this important?

The dataset is imbalanced.

This means that the number of non-purchasing sessions is considerably larger than the number of purchasing sessions.

A model could achieve apparently high accuracy by predicting that most visitors will not purchase.

However, such a model might fail to identify a substantial number of actual purchasing sessions.

This is why the project evaluates additional metrics such as precision, recall, F1-score, and PR-AUC.

## 6.3 Numerical Feature Distributions

The Numerical Feature Distributions section displays:

`numeric_distributions.png`

It presents the distributions of numerical variables.

Examples include:

- Administrative.
- Informational.
- ProductRelated.
- Administrative_Duration.
- Informational_Duration.
- ProductRelated_Duration.
- BounceRates.
- ExitRates.
- PageValues.
- SpecialDay.

### What does a distribution show?

A distribution illustrates how frequently different values occur.

For example, the ProductRelated variable represents the number of product-related pages visited during a session.

Its distribution helps reveal whether most visitors inspect only a small number of product pages or whether sessions involving many product pages are common.

Similarly, duration variables help describe how long visitors spend browsing different types of pages.

### Why is this useful?

Distributions can reveal:

- Skewed numerical variables.
- Concentrations of zero values.
- Unusually large observations.
- Differences in the ranges of variables.

These characteristics help developers understand the dataset before selecting and evaluating machine-learning methods.

## 6.4 Feature Correlations

The Feature Correlations section displays:

`correlation_heatmap.png`

A correlation heatmap illustrates the relationships between numerical variables.

Correlation coefficients generally range between -1 and +1.

| Correlation | Interpretation |
|---|---|
| +1 | Perfect positive linear relationship |
| 0 | No linear correlation |
| -1 | Perfect negative linear relationship |

A positive correlation means that two variables tend to increase together.

A negative correlation means that one variable tends to decrease as the other increases.

A value near zero indicates a weak linear relationship.

### Why is this useful?

Correlation analysis can help identify relationships between variables.

For example, BounceRates and ExitRates describe related aspects of browsing behaviour.

However, correlation does not establish causation.

A strong correlation does not prove that one variable causes changes in another.

## 6.5 Statistical Summary

The Statistical Summary section reads:

`eda_summary.txt`

The complete report is displayed inside an expandable panel.

The report includes information such as:

**Dataset dimensions**

The number of rows and columns.

**Data types**

Whether each variable contains numerical, categorical, or Boolean values.

**Descriptive statistics**

For numerical variables, the summary includes:

- Count.
- Mean.
- Standard deviation.
- Minimum.
- 25th percentile.
- Median.
- 75th percentile.
- Maximum.

For categorical variables, it includes information such as:

- Number of unique values.
- Most frequent value.
- Frequency of the most frequent value.

**Missing values**

The number of missing observations in each column.

**Duplicate observations**

The number of exact duplicate rows.

**Target distribution**

The number and proportion of purchasing and non-purchasing sessions.

### Why is this useful?

The statistical summary provides a compact description of the dataset without requiring users to inspect every record individually.

It also helps justify preprocessing decisions, such as duplicate removal and the use of stratified sampling.

---

# 7. Model Evaluation

## 7.1 Purpose

The Model Evaluation page presents the performance of the project's AdaBoost classifier.

Unlike the Advanced Experiments page, which compares several algorithms, this page focuses on the designated AdaBoost model and its detailed evaluation.

The application reads the results from:

`outputs/adaboost/`

The metrics are loaded from:

`metrics.json`

The visualizations are loaded from:

`outputs/adaboost/figures/`

## 7.2 Performance Metrics

The application displays seven evaluation metrics.

Understanding these metrics is essential because each one measures a different aspect of model performance.

### A. Accuracy

Accuracy measures the proportion of all predictions that are correct.

Formula:

Accuracy = Correct Predictions / Total Predictions

For example, an accuracy of 0.8853 means that approximately 88.53% of the test-set predictions were correct.

**Limitation:**

Accuracy can be misleading when a dataset contains imbalanced classes.

A model may predict the majority class frequently and still achieve high accuracy while performing poorly on the minority class.

### B. Precision

Precision measures how many sessions predicted as purchases actually resulted in purchases.

Formula:

Precision = True Positives / (True Positives + False Positives)

High precision means that the model makes fewer false purchase predictions.

In a business context, this is useful when incorrectly identifying a visitor as a likely purchaser has a significant cost.

### C. Recall

Recall measures how many actual purchasing sessions the model successfully identifies.

Formula:

Recall = True Positives / (True Positives + False Negatives)

High recall means that the model misses fewer actual purchasing sessions.

This is particularly relevant when identifying potential customers is important.

### D. F1-Score

F1-score combines precision and recall using their harmonic mean.

Formula:

F1 = 2 × (Precision × Recall) / (Precision + Recall)

It provides a single measure that considers both false purchase predictions and missed purchases.

This is especially useful when evaluating an imbalanced classification problem.

### E. ROC-AUC

ROC-AUC measures the model's ability to distinguish between the two classes across different classification thresholds.

The ROC curve plots:

- True Positive Rate.
- False Positive Rate.

A higher ROC-AUC generally indicates better class discrimination.

An AUC of 1.0 represents perfect discrimination, while an AUC of 0.5 represents performance equivalent to random ranking under the standard interpretation.

### F. PR-AUC

PR-AUC evaluates the relationship between precision and recall across different thresholds.

It is particularly useful when the positive class is relatively uncommon.

In this project, the positive class represents purchasing sessions.

PR-AUC helps evaluate whether the model can identify purchasing sessions while maintaining useful precision.

The project reports average precision as its PR-AUC-related metric.

### G. Cohen's Kappa

Cohen's Kappa measures agreement between the model's predictions and actual labels while accounting for the agreement expected by chance.

A higher value indicates stronger agreement beyond chance.

It provides another perspective on classification quality, especially when the class distribution is imbalanced.

## 7.3 Confusion Matrix

The Confusion Matrix section displays:

`confusion_matrix.png`

A confusion matrix summarizes the model's predictions against the actual classes.

It contains four categories.

**True Positive (TP)**

The model predicts a purchase, and the visitor actually purchases.

**True Negative (TN)**

The model predicts no purchase, and the visitor does not purchase.

**False Positive (FP)**

The model predicts a purchase, but the visitor does not purchase.

**False Negative (FN)**

The model predicts no purchase, but the visitor actually purchases.

### Why is this important?

The confusion matrix helps explain the types of mistakes made by the classifier.

For an online retailer, false positives and false negatives can have different business consequences.

For example:

- False positives may result in unnecessary marketing efforts.
- False negatives may cause potential customers to be overlooked.

The matrix provides the underlying counts used by several classification metrics.

## 7.4 ROC Curve

The ROC Curve section displays:

`roc_curve.png`

The Receiver Operating Characteristic curve shows how the true positive rate changes relative to the false positive rate at different classification thresholds.

It helps evaluate how effectively the classifier separates purchasing sessions from non-purchasing sessions.

The curve is useful because it examines model discrimination across multiple thresholds rather than relying on a single classification decision.

## 7.5 Precision-Recall Curve

The Precision-Recall Curve section displays:

`pr_curve.png`

This graph shows how precision and recall change as the classification threshold changes.

It is especially relevant to this project because purchasing sessions represent only about 15.5% of the original dataset.

A model that identifies more purchasing sessions may also generate more false positives.

The precision-recall curve helps visualize this trade-off.

## 7.6 Feature Importance

The Feature Importance section displays:

`feature_importance_top15.png`

This visualization ranks the most influential features used by the AdaBoost model.

Feature importance helps identify which input variables contributed most to the model's predictive decisions according to the model's importance calculation.

The project also provides an expandable grouped feature importance visualization:

`feature_importance_grouped.png`

### What is grouped feature importance?

Categorical variables are converted into multiple columns during one-hot encoding.

For example, the Month variable becomes several encoded columns.

Grouped feature importance combines the importance values of encoded columns belonging to the same original feature.

This makes the results easier to interpret in terms of the original dataset variables.

### Why is feature importance useful?

It helps answer questions such as:

- Which browsing characteristics are most influential?
- Are product-page interactions important?
- Do exit and bounce behaviour contribute to predictions?
- Which original variables have the greatest overall influence?

Feature importance describes predictive contribution, not necessarily causation.

---

# 8. Advanced Experiments

## 8.1 Purpose

The Advanced Experiments page is the most extensive analytical section of the application.

It provides access to additional experiments designed to investigate different aspects of machine-learning performance.

The page contains six main experiment areas:

1. Model Comparison.
2. SMOTE Experiment Analysis.
3. PageValues Ablation Analysis.
4. Stratified 5-Fold Cross-Validation.
5. Threshold Optimization.
6. Permutation Feature Importance.

It also provides additional visualizations and classification reports.

The results are loaded from:

`outputs/advanced_experiments/`

The majority of the experiments are precomputed by the advanced experiments Python module.

The GUI allows users to inspect and interact with those results without rerunning the experiments.

---

## 8.2 Experiment 1: Model Comparison

### Purpose

This experiment compares the baseline performance of four classification algorithms:

- Logistic Regression.
- Random Forest.
- AdaBoost.
- Gradient Boosting.

All models are evaluated using the shared training and held-out testing data.

This makes the comparison more meaningful because the algorithms are assessed using the same data partition.

### Available metrics

The user can select one of seven metrics:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Matthews Correlation Coefficient.

### Interactive chart

The metric-selection dropdown controls which performance measure is displayed.

For example, selecting F1-score changes the chart to compare the four models using F1-score.

Selecting ROC-AUC displays the same models using ROC-AUC.

### Exact Performance Values

Below the chart, a table displays the numerical results for the selected metric.

The table is sorted from highest to lowest performance.

This allows users to inspect exact values instead of relying only on visual comparisons.

### Full Model Comparison

An expandable panel displays the complete model comparison dataset.

### F1 Comparison Visualization

The page also displays:

`model_comparison_f1.png`

This is a pre-generated visualization of F1-score performance across the baseline models.

### Classification Reports

Another expandable panel displays the complete classification reports.

These reports provide precision, recall, F1-score, and support for each class.

### Why is this experiment useful?

Different algorithms have different strengths.

One model may achieve higher accuracy, while another may identify more purchasing sessions.

The comparison helps determine which model performs best under the project's evaluation criteria.

---

## 8.3 Experiment 2: SMOTE Analysis

### Purpose

SMOTE stands for Synthetic Minority Over-sampling Technique.

It is used to address class imbalance in classification datasets.

The original dataset contains significantly more non-purchasing sessions than purchasing sessions.

This imbalance can make it difficult for a model to learn patterns associated with the minority class.

SMOTE attempts to address this by generating synthetic minority-class training examples.

### How does SMOTE work?

SMOTE examines minority-class observations and identifies nearby minority-class examples.

It generates new synthetic observations by interpolating between selected examples.

This increases the number of minority-class training observations.

The generated samples are not simply exact copies of existing observations.

### How is it used in this project?

The experiment compares:

- Models trained using the original training data.
- Models trained using SMOTE-resampled training data.

The evaluation is performed using the same held-out test set.

An important methodological rule is that SMOTE must be applied only to the training data.

The test set must remain untouched so that the evaluation represents performance on the original data distribution.

### Interactive metric selection

The user can select:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Matthews Correlation.

The chart compares original and SMOTE results for each model.

### Performance table

The table displays each model alongside its dataset condition:

- Original.
- SMOTE.

The selected metric is displayed for both conditions.

### SMOTE Performance Summary

The application identifies the model with the highest value for the selected metric among the SMOTE results.

It displays:

- The best-performing SMOTE model.
- Its corresponding metric score.

### Why is this experiment useful?

It helps determine whether addressing class imbalance improves predictive performance.

However, SMOTE does not guarantee that every evaluation metric will improve.

For example, recall may increase while precision decreases.

The results must therefore be interpreted using several metrics rather than accuracy alone.

---

## 8.4 Experiment 3: PageValues Ablation Analysis

### Purpose

Ablation analysis investigates how removing a particular feature affects model performance.

In this experiment, the selected feature is:

**PageValues**

PageValues is a numerical variable associated with the value of pages viewed during a browsing session.

The experiment investigates whether the models depend heavily on this feature.

### Experimental conditions

The application compares:

**With PageValues**

The original baseline feature set, including PageValues.

**Without PageValues**

A feature set in which PageValues has been removed.

Both conditions are evaluated using the same set of models.

### Interactive metric selection

The user can select:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Matthews Correlation.

The chart displays the performance difference between the two feature conditions.

### Performance table

The table provides exact values for every model under both conditions.

An expandable panel displays the complete ablation results.

### Why is this experiment useful?

It investigates the importance of PageValues to predictive performance.

If removing the feature causes a significant performance reduction, this suggests that the feature contains substantial predictive information for the evaluated models.

It also provides evidence about how much the models rely on this particular variable.

However, a performance decrease does not prove that PageValues causes purchasing behaviour.

It indicates that the feature contributes useful predictive information within the tested modelling setup.

---

## 8.5 Experiment 4: Stratified 5-Fold Cross-Validation

### Purpose

Cross-validation is a technique used to evaluate how consistently a machine-learning model performs across different subsets of the available training data.

Instead of relying on a single training/validation partition, the data is divided into several folds.

This project uses stratified five-fold cross-validation.

### How does five-fold cross-validation work?

The available training data is divided into five approximately equal subsets.

The model is trained and evaluated five times.

During each iteration:

1. Four folds are used for training.
2. The remaining fold is used for validation.
3. The validation fold changes during the next iteration.

After five iterations, every fold has been used for validation once.

### What does stratified mean?

Stratification attempts to preserve the proportion of purchasing and non-purchasing sessions in each fold.

This is particularly important because the dataset is imbalanced.

Without stratification, some folds could contain disproportionately different class distributions.

### Interactive metric selection

The application allows users to select:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.

The chart displays the mean score across the five folds for each model.

### Mean and Standard Deviation

The results table presents:

**Mean**

The average performance across the five validation folds.

**Standard deviation**

A measure of how much the results vary between folds.

A lower standard deviation generally indicates more consistent performance across the different folds.

For example:

`0.6500 ± 0.0200`

means that the average score is 0.6500, with a standard deviation of 0.0200.

### Best Performing Model

The application identifies the model with the highest mean value for the selected metric.

### Why is this experiment useful?

A model may perform well on one particular data split but less consistently on another.

Cross-validation provides a broader view of performance stability.

It helps determine whether a model's performance is relatively consistent rather than depending heavily on one particular validation partition.

---

## 8.6 Experiment 5: Threshold Optimization

### Purpose

Classification threshold optimization investigates how changing the decision threshold affects classification performance.

Many classification algorithms produce probabilities or scores indicating how likely an observation belongs to the positive class.

A threshold determines when the model classifies an observation as positive.

For this project:

- Positive class: Purchase.
- Negative class: No purchase.

### What is a classification threshold?

A threshold is the cutoff used to convert a predicted probability into a class prediction.

For example, at a threshold of 0.50:

- A predicted probability at or above 0.50 is classified as a purchase.
- A predicted probability below 0.50 is classified as no purchase.

Changing the threshold changes the balance between precision and recall.

### Interactive threshold slider

The application provides a slider that allows users to select an evaluated classification threshold.

The slider operates within the range available in the saved threshold-search results.

The application then selects the nearest evaluated threshold and displays its results.

### Displayed metrics

Three metrics are shown:

**Precision**

The proportion of predicted purchases that were actually purchases.

**Recall**

The proportion of actual purchases successfully identified.

**F1-score**

The harmonic mean of precision and recall.

### Performance Across Thresholds

The line chart displays precision, recall, and F1-score across the evaluated thresholds.

This allows users to observe how the metrics change as the classification threshold changes.

### Selected Threshold Results

The application also displays the exact row corresponding to the selected evaluated threshold.

### Complete Threshold Search Results

An expandable table displays all evaluated threshold results.

Another expandable panel displays the original threshold summary stored in:

`threshold_summary.json`

### Why is this experiment useful?

The default threshold of 0.50 is not necessarily the best threshold for every application.

For example:

- A lower threshold may identify more purchasing sessions.
- A higher threshold may reduce false purchase predictions.

Threshold optimization helps identify a more suitable decision rule according to the desired balance between precision and recall.

### Important methodological detail

The threshold-search results are precomputed.

Moving the slider does not retrain the model or recalculate predictions. It selects the closest available row from the existing threshold-search dataset.

The project also reports its selected AdaBoost threshold using training out-of-fold F1 results. This is important because the held-out test set should not be used to tune the threshold.

---

## 8.7 Experiment 6: Permutation Feature Importance

### Purpose

Permutation Feature Importance measures how much a model's predictive performance depends on individual input features.

It provides another way to investigate feature relevance, separate from the built-in importance values displayed on the AdaBoost evaluation page.

### How does permutation importance work?

The basic procedure is:

1. Evaluate the trained model using the original feature values.
2. Select one feature.
3. Randomly shuffle the values of that feature.
4. Evaluate the model again.
5. Measure how much predictive performance decreases.

If shuffling a feature causes a substantial decrease in performance, the feature is considered important to the model's predictions.

If performance changes very little, the model may depend less on that feature.

### Mean Importance

The experiment reports the mean importance value.

Higher values generally indicate a greater contribution to predictive performance under the chosen scoring procedure.

### Standard Deviation

The standard deviation indicates the variation in the measured importance values across repeated permutations.

### Interactive Top Features Slider

The user can select how many of the most important features should appear in the chart.

For example:

- Top 5.
- Top 10.
- Top 15.
- More, depending on the number of available features.

The chart updates according to the selected number.

### Most Important Feature

The application identifies the feature with the highest recorded mean importance.

It displays:

- The feature name.
- Its mean importance value.

### Feature Importance Details

A table displays the selected top features, their mean importance, and their standard deviation.

An expandable panel provides the complete permutation importance dataset.

### Original Visualization

If available, the application also provides the original experiment visualization:

`permutation_importance.png`

### Why is this experiment useful?

Permutation importance helps identify which variables the model relies on most when making predictions.

It provides an interpretable way to investigate model behaviour.

It should not be interpreted as proof of causation.

Also, correlated features can influence one another's permutation importance, so the results should be interpreted in the context of the dataset.

---

# 9. Additional Experiment Visualizations

At the end of the Advanced Experiments page, the application provides an expandable section for additional visualizations.

## Confusion Matrices

The application loads:

`confusion_matrices.png`

This visualization presents the confusion matrices of the evaluated models.

It allows users to compare the types of classification errors made by different algorithms.

For example, one model may identify more actual purchases but also produce more false positives.

Comparing confusion matrices helps explain differences that may not be obvious from accuracy alone.

---

# 10. Understanding the Project's Saved Outputs

The GUI does not independently generate every chart or experiment result when a user opens a page.

Most pages load previously generated files from the project's output directories.

The directory structure is organized as follows:

```text
Purchaser-Intention-ML/
│
├── app.py
├── run_project.py
├── requirements.txt
│
├── data/
│   └── online_shoppers_intention.csv
│
└── outputs/
    │
    ├── eda/
    │   ├── revenue_distribution.png
    │   ├── numeric_distributions.png
    │   ├── correlation_heatmap.png
    │   └── eda_summary.txt
    │
    ├── splits/
    │
    ├── adaboost/
    │   ├── metrics.json
    │   ├── feature_importance.csv
    │   ├── feature_importance_grouped.csv
    │   ├── test_predictions.csv
    │   └── figures/
    │
    └── advanced_experiments/
        ├── model_comparison.csv
        ├── smote_comparison.csv
        ├── pagevalues_ablation.csv
        ├── stratified_5fold_cv.csv
        ├── threshold_search.csv
        ├── threshold_summary.json
        ├── permutation_importance.csv
        └── additional experiment files
```

The directory structure above illustrates the main outputs used by the application. Individual directories may contain additional files.

## 10.1 Why save experiment results?

Saving results provides several advantages:

- The application can load results without repeating expensive computations.
- Users can inspect experiments independently of the pipeline execution.
- The project can preserve experiment outputs for reproducibility.
- Results can be shared with other team members.
- The GUI remains responsive when browsing previously generated results.

## 10.2 What happens when results are missing?

The application checks whether the required files exist.

If an output directory or specific result file is missing, the application displays a warning instead of attempting to display nonexistent data.

For example, if EDA results have not been generated, the EDA page recommends running the pipeline first.

---

# 11. How the GUI Works Internally

This section explains the basic technical architecture in accessible language.

## 11.1 Streamlit

Streamlit is the Python framework used to create the graphical interface.

It allows developers to build interactive web applications using Python rather than manually creating a traditional frontend with separate HTML, CSS, and JavaScript application code.

The project uses Streamlit to create:

- Pages.
- Navigation.
- Buttons.
- Charts.
- Tables.
- Metrics.
- Expandable sections.
- Interactive controls.

## 11.2 Pandas

Pandas is used to read and manipulate structured data.

For example, the application uses Pandas to:

- Read the original dataset.
- Load experiment CSV files.
- Combine baseline and SMOTE results.
- Organize model comparison tables.
- Sort feature importance values.
- Prepare data for charts.

## 11.3 Pathlib

The application uses Python's `Path` functionality to construct paths to the dataset and generated results.

For example:

```python
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "online_shoppers_intention.csv"
OUTPUTS_PATH = ROOT / "outputs"
```

This allows the application to locate project files relative to its own location.

## 11.4 Subprocess

The application uses Python's subprocess functionality to execute the project pipeline.

When the user clicks Run Entire Pipeline, the application launches the separate Python process responsible for executing `run_project.py`.

This means the GUI does not need to contain the implementation of every machine-learning operation.

Instead, it communicates with the existing pipeline.

## 11.5 JSON and CSV Files

The application uses two important formats for loading saved results.

**CSV**

CSV files store tabular data.

Examples include:

- Model comparison results.
- SMOTE comparison results.
- Cross-validation results.
- Feature importance values.
- Threshold-search results.

**JSON**

JSON files store structured information.

For example, `metrics.json` stores AdaBoost evaluation metrics, while `threshold_summary.json` stores the threshold experiment summary.

## 11.6 HTML and CSS

The application uses custom CSS for its visual theme.

It also uses HTML inside Streamlit Markdown blocks to construct the dashboard banner, custom metric cards, and styled statistical report.

This gives the interface a more customized appearance than the default Streamlit layout.

---

# 12. Important Machine-Learning Concepts Used in the GUI

This section provides a quick reference for understanding the terminology used throughout the application.

| Term | Simple explanation |
|---|---|
| Dataset | A collection of observations and their associated variables |
| Observation | One recorded browsing session |
| Feature | An input variable describing an observation |
| Target variable | The value the model attempts to predict |
| Classification | Predicting which category an observation belongs to |
| Binary classification | Classification involving two possible classes |
| Training set | Data used to teach the model |
| Test set | Separate data used to evaluate the trained model |
| Stratification | Maintaining class proportions when splitting data |
| One-hot encoding | Converting categorical values into numerical columns |
| Class imbalance | When one target class has substantially more observations than another |
| SMOTE | A method that creates synthetic minority-class training observations |
| Cross-validation | Repeating model evaluation across different data folds |
| Threshold | The cutoff used to convert a prediction score into a class |
| Feature importance | A measure of how much a feature contributes to model predictions |
| Ablation | Testing a model after removing a selected component or feature |
| Precision | How reliable positive predictions are |
| Recall | How many actual positive cases are identified |
| F1-score | A combined measure of precision and recall |
| ROC-AUC | A measure of class discrimination across thresholds |
| PR-AUC | A measure of precision-recall performance across thresholds |
| Confusion matrix | A table showing correct and incorrect predictions |

---

# 13. Recommended Application Demonstration

The following sequence provides a logical way to demonstrate the application during a project presentation.

## Step 1: Start at the Dashboard

Introduce the project.

Explain:

- The objective.
- The dataset size.
- The number of input features.
- The target variable.
- The general machine-learning workflow.

A useful explanation:

"Our project uses browsing-session information to predict whether an online shopper will complete a purchase. We first examine and prepare the dataset, then train and evaluate classification models, and finally perform additional experiments to understand their behaviour."

## Step 2: Open Exploratory Data Analysis

Show the Revenue Distribution.

Explain the class imbalance.

Then show the numerical distributions and correlation heatmap.

Finally, open the statistical summary to demonstrate the dataset's descriptive information.

## Step 3: Open Run Pipeline

Explain that the application can execute the complete workflow through one button.

Show the five pipeline stages and explain the purpose of each.

There is no need to rerun the pipeline during every presentation if the results have already been generated.

## Step 4: Open Model Evaluation

Explain why the project evaluates more than accuracy.

Show:

- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Confusion matrix.
- Classification curves.
- Feature importance.

Explain how the model identifies purchasing sessions and what types of errors it makes.

## Step 5: Open Advanced Experiments

This is the most important section for demonstrating the project's analytical depth.

Recommended order:

1. Model Comparison: Show how the four algorithms perform differently.
2. SMOTE: Explain how class imbalance is addressed experimentally.
3. PageValues Ablation: Demonstrate the effect of removing an individual feature.
4. Cross-Validation: Explain model stability across five folds.
5. Threshold Optimization: Show the precision-recall trade-off.
6. Permutation Importance: Explain which features the model relies on.

Finish by showing the additional confusion matrices.

---

# 14. Frequently Asked Project Discussion Questions

## Q1. What is the purpose of the GUI?

The GUI provides a centralized interface for executing the machine-learning pipeline and exploring its generated results.

It makes the project easier to understand, demonstrate, and interact with without requiring users to manually execute individual scripts or inspect output files.

## Q2. Does the GUI train the models every time a page is opened?

No.

Most pages load previously generated results from CSV, JSON, and image files.

The Run Pipeline page is responsible for executing the project workflow and regenerating the results.

## Q3. Why did you use Streamlit?

Streamlit allows us to create an interactive Python-based web interface without building a separate frontend application.

It integrates naturally with Pandas and the machine-learning tools used in our project.

## Q4. Why is the dataset imbalanced?

Only approximately 15.47% of the original browsing sessions resulted in a purchase.

The remaining 84.53% did not result in a purchase.

This makes it important to evaluate the minority purchasing class carefully.

## Q5. Why is accuracy not enough?

A model can achieve high accuracy by predicting the majority class frequently.

However, this does not guarantee that it identifies purchasing sessions effectively.

Precision, recall, F1-score, PR-AUC, and other metrics provide a more complete evaluation.

## Q6. Why did you use SMOTE?

We used SMOTE to investigate whether generating synthetic minority-class training observations could improve the models' ability to identify purchasing sessions.

We compared its results against the original baseline models using the same held-out test set.

## Q7. Why did you perform PageValues ablation?

We wanted to investigate how much predictive information PageValues contributes to the models.

By comparing performance with and without the feature, we can assess its importance within the experimental setup.

## Q8. Why did you use cross-validation?

A single train/test split provides one evaluation.

Five-fold cross-validation allows us to examine performance across multiple training and validation combinations.

This provides additional evidence about model stability.

## Q9. Why optimize the classification threshold?

The default threshold of 0.50 is not necessarily the best choice for an imbalanced classification problem.

Changing the threshold allows us to investigate the trade-off between identifying more actual purchases and avoiding false purchase predictions.

## Q10. What is the difference between model feature importance and permutation importance?

Model feature importance uses the model's own importance calculation.

Permutation importance measures how much predictive performance changes when individual feature values are randomly shuffled.

They provide different perspectives on feature relevance.

## Q11. Does feature importance prove that a variable causes purchasing behaviour?

No.

Feature importance describes the relationship between a feature and the model's predictive performance or decisions.

It does not establish a causal relationship.

## Q12. Why do all models use the same train/test split?

Using the same split makes comparisons fairer because differences in performance are less likely to result from different data partitions.

It allows the team to compare algorithms under consistent evaluation conditions.

## Q13. Why does the application save results in output directories?

Saving results avoids unnecessary recomputation and allows the GUI to load experiment outputs quickly.

It also helps preserve and share the project's results.

## Q14. Can the user change the model's parameters from the GUI?

The current GUI does not provide general model-training parameter controls.

Its interactive controls are primarily used to explore saved experiment results.

Model implementation and experiment configuration remain in the Python source files.

## Q15. Can the application predict whether a new visitor will purchase?

The current GUI is an analytical and evaluation interface.

It does not currently include a form for entering a new visitor's browsing information and obtaining an individual purchase prediction.

Its purpose is to demonstrate the dataset, workflow, model evaluation, and experiments.

---

# 15. Important Limitations and Technical Notes

For an accurate project presentation, it is important to understand what the current implementation does and does not provide.

1. The GUI runs locally through Streamlit; it is not currently a publicly hosted production application.
2. The Dashboard reads the original dataset directly from the data directory.
3. EDA, model evaluation, and advanced experiment pages rely on previously generated output files.
4. Interactive charts and selectors explore saved results rather than retraining models.
5. The Run Pipeline page executes the actual project runner in a separate process.
6. The current Model Evaluation page focuses specifically on AdaBoost.
7. The four-model comparison is available inside Advanced Experiments.
8. The application does not currently provide individual predictions for newly entered visitor sessions.
9. Missing result files are reported through warnings rather than automatically regenerated.
10. The application does not provide general model hyperparameter tuning controls.

Understanding these distinctions is important when explaining the application to an examiner.

---

# 16. Final Summary

The Online Shoppers ML Analytics Platform provides a graphical interface for the major components of the Online Shoppers Purchasing Intention project.

Its functionality can be summarized in five main sections:

**Dashboard**

Introduces the project, displays dataset information, and summarizes the workflow.

**Run Pipeline**

Executes the complete machine-learning workflow through a single interface.

**Exploratory Data Analysis**

Presents dataset distributions, correlations, and statistical information.

**Model Evaluation**

Provides a detailed evaluation of the AdaBoost classifier using multiple metrics and visualizations.

**Advanced Experiments**

Allows users to investigate baseline model performance, class imbalance, feature contributions, cross-validation, and classification thresholds.

Together, these sections transform the project's underlying Python scripts and generated experimental results into an organized, interactive analytical application.

The GUI is therefore not simply a collection of charts. It serves as the presentation and exploration layer of the complete machine-learning project, making its methodology and results accessible to both technical and non-technical users.
