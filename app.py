
import html
from pathlib import Path

import pandas as pd
import streamlit as st
import os
import subprocess
import sys

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "online_shoppers_intention.csv"
OUTPUTS_PATH = ROOT / "outputs"


st.set_page_config(
    page_title="Online Shoppers | ML Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# CUSTOM VISUAL THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #f4f7fb;
    color: #172033;
}

/* Main content spacing */
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #101c2e;
}

[data-testid="stSidebar"] * {
    color: #e8eef7;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #a9b9ce;
}

/* Headings */
h1 {
    color: #14243a;
    font-weight: 750;
    letter-spacing: -0.8px;
}

h2, h3 {
    color: #20334d;
    font-weight: 650;
}

[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
    color: #14243a !important;
}

div[data-testid="stMetric"] {
    background-color: #101c2e;
    border: 1px solid #263b55;
    border-radius: 10px;
    padding: 16px;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label p,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #e8eef7 !important;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    width: 100%;
    margin: 12px 0 28px 0;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #e2e9f2;
    border-radius: 12px;
    padding: 22px 16px;
    min-width: 0;
    box-shadow: 0 2px 8px rgba(20, 36, 58, 0.04);
}

.metric-label {
    color: #64748b;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 12px;
    overflow-wrap: anywhere;
}

.metric-value {
    color: #14243a;
    font-size: clamp(20px, 2vw, 30px);
    font-weight: 750;
    line-height: 1.2;
    overflow-wrap: anywhere;
}

@media (max-width: 800px) {
    .metric-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

/* Buttons */
.stButton > button {
    background-color: #087f8c;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: #066873;
    color: white;
    border: none;
}

/* Dataframes and tables */
[data-testid="stDataFrame"] {
    border: 1px solid #e2e9f2;
    border-radius: 10px;
    overflow: hidden;
}

div[data-testid="stDataFrame"] {
    background-color: #101c2e;
    border: 1px solid #263b55;
    border-radius: 10px;
    padding: 8px;
}

div[data-testid="stDataFrame"] * {
    color: #e8eef7 !important;
}

div[data-testid="stChart"] text {
    fill: #14243a !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #ffffff;
    border: 1px solid #e2e9f2;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #dce5ef;
}

/* Captions */
.stCaption {
    color: #718096;
}

</style>
""", unsafe_allow_html=True)



# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🛒 Online Shoppers")
st.sidebar.caption("ML Analytics Platform")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Run Pipeline",
        "Exploratory Data Analysis",
        "Model Evaluation",
        "Advanced Experiments",
    ],
)

st.sidebar.divider()
st.sidebar.caption("MACHINE LEARNING PROJECT")
st.sidebar.caption("Team Project | 2026")

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

   
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #14243a, #087f8c);
        padding: 34px 38px;
        border-radius: 16px;
        margin-bottom: 28px;
    ">
        <div style="
            color: #a9e5e5;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 2px;
            margin-bottom: 10px;
        ">
            MACHINE LEARNING PROJECT
        </div>
        <div style="
            color: white;
            font-size: 32px;
            font-weight: 750;
            margin-bottom: 10px;
        ">
            Online Shoppers Purchasing Intention
        </div>
        <div style="
            color: #d5e5ee;
            font-size: 16px;
            max-width: 800px;
            line-height: 1.6;
        ">
            An end-to-end machine learning project exploring
            customer purchasing behaviour through data analysis,
            predictive modelling, and advanced experiments.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    
    st.subheader("Project Workflow")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="
            background: white;
            border: 1px solid #e2e9f2;
            border-radius: 12px;
            padding: 22px;
            min-height: 230px;
        ">
            <div style="font-size: 25px; margin-bottom: 10px;">📊</div>
            <div style="
                color: #14243a;
                font-size: 19px;
                font-weight: 700;
                margin-bottom: 14px;
            ">Data Processing</div>
            <div style="color: #52647a; line-height: 2;">
                • Dataset acquisition<br>
                • Exploratory data analysis<br>
                • Duplicate removal<br>
                • One-hot encoding<br>
                • Stratified train/test split
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="
            background: white;
            border: 1px solid #e2e9f2;
            border-radius: 12px;
            padding: 22px;
            min-height: 230px;
        ">
            <div style="font-size: 25px; margin-bottom: 10px;">🧠</div>
            <div style="
                color: #14243a;
                font-size: 19px;
                font-weight: 700;
                margin-bottom: 14px;
            ">Machine Learning</div>
            <div style="color: #52647a; line-height: 2;">
                • Logistic Regression<br>
                • Random Forest<br>
                • AdaBoost<br>
                • Gradient Boosting<br>
                • SMOTE and advanced experiments
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    
    
    # Dataset information
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)

        total_rows = len(df)
        total_features = len(df.columns) - 1
        purchase_rate = df["Revenue"].mean() * 100

        st.markdown(f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Total Records</div>
                <div class="metric-value">{total_rows:,}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Input Features</div>
                <div class="metric-value">{total_features}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Purchase Rate</div>
                <div class="metric-value">{purchase_rate:.2f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Target Variable</div>
                <div class="metric-value">Revenue</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Dataset Overview")

        st.write(
            "The dataset contains online shopping session "
            "information used to predict whether a visitor "
            "will complete a purchase."
        )

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.warning(
            "Dataset not found. Run the project pipeline "
            "to download and prepare the dataset."
        )

    st.divider()

    st.subheader("Project Components")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Data Processing")
        st.write("- Dataset acquisition")
        st.write("- Exploratory data analysis")
        st.write("- Duplicate removal")
        st.write("- One-hot encoding")
        st.write("- Stratified train/test split")

    with col2:
        st.markdown("### Machine Learning")
        st.write("- Logistic Regression")
        st.write("- Random Forest")
        st.write("- AdaBoost")
        st.write("- Gradient Boosting")
        st.write("- SMOTE and advanced experiments")


# --------------------------------------------------
# RUN PIPELINE
# --------------------------------------------------

elif page == "Run Pipeline":

    st.title("Run Project Pipeline")
    st.write(
        "Execute the complete machine learning workflow "
        "from dataset acquisition to advanced experiments."
    )

    st.divider()

    st.subheader("Pipeline stages")

    stages = [
        "Dataset download (if needed)",
        "Exploratory data analysis",
        "Shared preprocessing",
        "AdaBoost evaluation",
        "Advanced experiments",
    ]

    for i, stage in enumerate(stages, 1):
        st.write(f"{i}. {stage}")

    st.divider()

    if not (ROOT / "run_project.py").exists():
        st.error("run_project.py was not found in the project directory.")

    else:
        st.info(
            "The pipeline may take around a minute to complete. "
            "Keep this page open while it runs."
        )

        if st.button("▶ Run Entire Pipeline", type="primary"):

            command = [sys.executable, "-u", "run_project.py"]

            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"

            total_steps = 5 if not DATA_PATH.exists() else 4
            completed_steps = 0
            logs = []

            progress = st.progress(0)
            log_display = st.empty()

            try:
                with st.status(
                    "Starting project pipeline...",
                    expanded=True,
                ) as status:

                    process = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        env=environment,
                    )

                    for line in process.stdout:
                        logs.append(line)

                        log_display.code(
                            "".join(logs[-80:]),
                            language="text",
                        )

                        if line.startswith("STARTING:"):
                            status.update(
                                label=line.strip(),
                                state="running",
                            )

                        if line.startswith("COMPLETED:"):
                            completed_steps += 1
                            progress.progress(
                                min(completed_steps / total_steps, 1.0)
                            )

                    return_code = process.wait()

                    if return_code == 0:
                        progress.progress(1.0)
                        status.update(
                            label="Pipeline completed successfully!",
                            state="complete",
                        )
                        st.success("All pipeline stages completed!")

                    else:
                        status.update(
                            label="Pipeline failed.",
                            state="error",
                        )
                        st.error(
                            f"Pipeline exited with error code {return_code}."
                        )

            except Exception as error:
                st.error(f"Could not run the pipeline: {error}")

# --------------------------------------------------
# EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

elif page == "Exploratory Data Analysis":

    st.title("Exploratory Data Analysis")
    st.write(
        "Explore the dataset's distributions, correlations, "
        "and statistical characteristics."
    )

    st.divider()

    EDA_PATH = OUTPUTS_PATH / "eda"

    # Check whether EDA results exist
    if not EDA_PATH.exists():
        st.warning(
            "EDA results not found. Run the project pipeline first."
        )

    else:

        # ------------------------------------------
        # REVENUE DISTRIBUTION
        # ------------------------------------------

        st.subheader("Revenue Distribution")

        revenue_image = EDA_PATH / "revenue_distribution.png"

        if revenue_image.exists():
            st.image(
                str(revenue_image),
                width="stretch",
                caption="Distribution of purchasing sessions by Revenue."
            )
        else:
            st.warning("Revenue distribution image is missing.")

        st.divider()

        # ------------------------------------------
        # NUMERICAL DISTRIBUTIONS
        # ------------------------------------------

        st.subheader("Numerical Feature Distributions")

        numerical_image = EDA_PATH / "numeric_distributions.png"

        if numerical_image.exists():
            st.image(
                str(numerical_image),
                width="stretch",
                caption="Distributions of numerical dataset features."
            )
        else:
            st.warning("Numerical distributions image is missing.")

        st.divider()

        # ------------------------------------------
        # CORRELATION HEATMAP
        # ------------------------------------------

        st.subheader("Feature Correlations")

        correlation_image = EDA_PATH / "correlation_heatmap.png"

        if correlation_image.exists():
            st.image(
                str(correlation_image),
                width="stretch",
                caption="Correlation heatmap of numerical features."
            )
        else:
            st.warning("Correlation heatmap is missing.")

        st.divider()

        # ------------------------------------------
        # EDA SUMMARY
        # ------------------------------------------

        st.subheader("Statistical Summary")

        summary_file = EDA_PATH / "eda_summary.txt"

        if summary_file.exists():

            with st.expander("View complete EDA report", expanded=True):

                summary = summary_file.read_text(encoding="utf-8")

                st.markdown(
                    f"""
                    <div style="
                        background-color: #101c2e;
                        color: #e8eef7;
                        padding: 22px;
                        border-radius: 10px;
                        border: 1px solid #263b55;
                        font-family: monospace;
                        font-size: 13px;
                        line-height: 1.7;
                        white-space: pre-wrap;
                        overflow-x: auto;
                    ">{html.escape(summary)}</div>
                    """,
                    unsafe_allow_html=True,
                )

        else:
            st.warning("EDA summary file is missing.")

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":

    import json

    st.title("AdaBoost Model Evaluation")
    st.write(
        "Evaluate the required AdaBoost classifier using "
        "held-out test set results."
    )

    st.divider()

    ADABOOST_PATH = OUTPUTS_PATH / "adaboost"
    FIGURES_PATH = ADABOOST_PATH / "figures"

    metrics_file = ADABOOST_PATH / "metrics.json"

    if not metrics_file.exists():
        st.warning(
            "Model evaluation results not found. "
            "Run the project pipeline first."
        )

    else:

        with open(metrics_file, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        # ------------------------------------------
        # PERFORMANCE METRICS
        # ------------------------------------------

        st.subheader("Performance Metrics")

        metric_aliases = {
            "accuracy": ["accuracy"],
            "precision": ["precision_purchase"],
            "recall": ["recall_purchase"],
            "f1_score": ["f1_purchase"],
            "roc_auc": ["roc_auc"],
            "pr_auc": ["pr_auc_average_precision"],
            "cohen_kappa": ["cohen_kappa"],
        }

        display_names = [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1_score", "F1 Score"),
            ("roc_auc", "ROC AUC"),
            ("pr_auc", "PR AUC"),
            ("cohen_kappa", "Cohen Kappa"),
        ]

        def find_metric(names):
            for name in names:
                if name in metrics:
                    return metrics[name]
            return None

        metric_values = {
            name: find_metric(aliases)
            for name, aliases in metric_aliases.items()
        }

        for start in range(0, len(display_names), 4):

            current_metrics = display_names[start:start + 4]
            columns = st.columns(len(current_metrics))

            for column, (key, label) in zip(columns, current_metrics):

                value = metric_values[key]

                if value is not None:
                    column.metric(label, f"{float(value):.4f}")
                else:
                    column.metric(label, "N/A")

        st.divider()

        # ------------------------------------------
        # CONFUSION MATRIX
        # ------------------------------------------

        st.subheader("Confusion Matrix")

        confusion_file = FIGURES_PATH / "confusion_matrix.png"

        if confusion_file.exists():
            st.image(
                str(confusion_file),
                width="stretch"
            )
        else:
            st.warning("Confusion matrix image is missing.")

        st.divider()

        # ------------------------------------------
        # ROC AND PRECISION-RECALL CURVES
        # ------------------------------------------

        st.subheader("Classification Curves")

        roc_file = FIGURES_PATH / "roc_curve.png"
        pr_file = FIGURES_PATH / "pr_curve.png"

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**ROC Curve**")

            if roc_file.exists():
                st.image(str(roc_file), width="stretch")
            else:
                st.warning("ROC curve is missing.")

        with col2:
            st.markdown("**Precision-Recall Curve**")

            if pr_file.exists():
                st.image(str(pr_file), width="stretch")
            else:
                st.warning("Precision-Recall curve is missing.")

        st.divider()

        # ------------------------------------------
        # FEATURE IMPORTANCE
        # ------------------------------------------

        st.subheader("Feature Importance")

        importance_file = FIGURES_PATH / "feature_importance_top15.png"

        if importance_file.exists():
            st.image(
                str(importance_file),
                width="stretch"
            )
        else:
            st.warning("Feature importance image is missing.")

        grouped_file = FIGURES_PATH / "feature_importance_grouped.png"

        if grouped_file.exists():

            with st.expander("View grouped feature importance"):
                st.image(
                    str(grouped_file),
                    width="stretch"
                )

# --------------------------------------------------
# ADVANCED EXPERIMENTS
# --------------------------------------------------

elif page == "Advanced Experiments":

    import json

    st.title("Advanced Experiments")
    st.write(
        "Explore model comparisons, imbalance handling, "
        "feature analysis, cross-validation and threshold optimization."
    )

    st.divider()

    ADVANCED_PATH = OUTPUTS_PATH / "advanced_experiments"

    if not ADVANCED_PATH.exists():
        st.warning(
            "Advanced experiment results not found. "
            "Run the project pipeline first."
        )

    else:

        # Helper: load and display CSV results
        def show_csv(filename, title, description=None):

            file_path = ADVANCED_PATH / filename

            st.subheader(title)

            if description:
                st.caption(description)

            if file_path.exists():
                data = pd.read_csv(file_path)

                st.dataframe(
                    data,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    f"{len(data):,} rows | {len(data.columns)} columns"
                )

            else:
                st.warning(f"{filename} was not found.")

        # Helper: display an existing experiment figure
        def show_image(filename, caption=None):

            image_path = ADVANCED_PATH / filename

            if image_path.exists():
                st.image(
                    str(image_path),
                    width="stretch",
                    caption=caption,
                )
            else:
                st.warning(f"{filename} was not found.")

        # --------------------------------------------------
        # 1. INTERACTIVE MODEL COMPARISON
        # --------------------------------------------------

        st.header("1. Model Comparison")

        st.write(
            "Compare the baseline performance of the four "
            "classification algorithms using interactive metrics."
        )

        comparison_file = ADVANCED_PATH / "model_comparison.csv"

        if comparison_file.exists():
            comparison_data = pd.read_csv(comparison_file)

            metric_options = {
                "Accuracy": "accuracy",
                "Precision": "precision",
                "Recall": "recall",
                "F1 Score": "f1",
                "ROC-AUC": "roc_auc",
                "PR-AUC": "pr_auc",
                "Matthews Correlation Coefficient": "mcc",
            }

            selected_metric = st.selectbox(
                "Select evaluation metric",
                options=list(metric_options.keys()),
                index=3,
            )

            metric_column = metric_options[selected_metric]

            chart_data = comparison_data[
                ["model", metric_column]
            ].set_index("model")

            st.subheader(f"Model Comparison — {selected_metric}")

            st.bar_chart(
                chart_data,
                y=metric_column,
                color="#087f8c",
            )

            st.subheader("Exact Performance Values")

            st.dataframe(
                comparison_data[
                    ["model", metric_column]
                ].sort_values(
                    by=metric_column,
                    ascending=False,
                ),
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "All results use the original training data "
                "and the shared held-out test set."
            )

        else:
            st.warning("Model comparison results were not found.")

        with st.expander("View complete model comparison results"):
            show_csv("model_comparison.csv", "Full Model Comparison")

        show_image(
            "model_comparison_f1.png",
            "F1-score comparison across baseline models.",
        )

        with st.expander("View complete classification reports"):
            report_file = ADVANCED_PATH / "classification_reports.txt"

            if report_file.exists():
                st.text(report_file.read_text(encoding="utf-8"))
            else:
                st.warning("Classification reports not found.")

        st.divider()

        # --------------------------------------------------
        # 2. INTERACTIVE SMOTE COMPARISON
        # --------------------------------------------------

        st.header("SMOTE Experiment Analysis")

        st.write(
            "Compare model performance after applying SMOTE to the training data "
            "against the original baseline models."
        )

        smote_file = ADVANCED_PATH / "smote_comparison.csv"
        baseline_file = ADVANCED_PATH / "model_comparison.csv"

        if smote_file.exists() and baseline_file.exists():
            smote_data = pd.read_csv(smote_file)
            baseline_data = pd.read_csv(baseline_file)

            smote_data["Dataset"] = "SMOTE"
            baseline_data["Dataset"] = "Original"

            comparison_data = pd.concat(
                [baseline_data, smote_data],
                ignore_index=True,
            )

            metric_options = {
                "Accuracy": "accuracy",
                "Precision": "precision",
                "Recall": "recall",
                "F1 Score": "f1",
                "ROC-AUC": "roc_auc",
                "PR-AUC": "pr_auc",
                "Matthews Correlation": "mcc",
            }

            selected_metric = st.selectbox(
                "Select performance metric",
                options=list(metric_options.keys()),
                index=3,
                key="smote_metric",
            )

            metric_column = metric_options[selected_metric]

            chart_data = comparison_data.pivot(
                index="model",
                columns="Dataset",
                values=metric_column,
            )

            st.subheader(f"Original vs SMOTE — {selected_metric}")

            st.bar_chart(
                chart_data,
                color=["#087f8c", "#e09f3e"],
            )

            st.subheader("Model Performance Comparison")

            st.dataframe(
                comparison_data[
                    ["model", "Dataset", metric_column]
                ].sort_values(
                    ["model", "Dataset"]
                ),
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("SMOTE Performance Summary")

            smote_best = smote_data.loc[smote_data[metric_column].idxmax()]

            col1, col2 = st.columns(2)

            col1.metric(
                f"Best SMOTE Model ({selected_metric})",
                smote_best["model"],
            )

            col2.metric(
                f"Best {selected_metric} Score",
                f"{smote_best[metric_column]:.4f}",
            )

            with st.expander("View complete SMOTE results"):
                st.dataframe(
                    smote_data,
                    use_container_width=True,
                    hide_index=True,
                )

        else:
            st.warning("SMOTE or baseline comparison results are missing.")

        st.divider()

        # --------------------------------------------------
        # 3. INTERACTIVE PAGEVALUES ABLATION
        # --------------------------------------------------

        st.header("PageValues Ablation Analysis")

        st.write(
            "Evaluate how removing PageValues affects the predictive performance "
            "of each model."
        )

        ablation_file = ADVANCED_PATH / "pagevalues_ablation.csv"
        baseline_file = ADVANCED_PATH / "model_comparison.csv"

        if ablation_file.exists() and baseline_file.exists():
            ablation_data = pd.read_csv(ablation_file)
            baseline_data = pd.read_csv(baseline_file)

            baseline_data["Dataset"] = "With PageValues"
            ablation_data["Dataset"] = "Without PageValues"

            comparison_data = pd.concat(
                [baseline_data, ablation_data],
                ignore_index=True,
            )

            metric_options = {
                "Accuracy": "accuracy",
                "Precision": "precision",
                "Recall": "recall",
                "F1 Score": "f1",
                "ROC-AUC": "roc_auc",
                "PR-AUC": "pr_auc",
                "Matthews Correlation": "mcc",
            }

            selected_metric = st.selectbox(
                "Select performance metric",
                list(metric_options.keys()),
                index=3,
                key="ablation_metric",
            )

            metric_column = metric_options[selected_metric]

            chart_data = comparison_data.pivot(
                index="model",
                columns="Dataset",
                values=metric_column,
            )

            st.subheader(f"Model Performance — {selected_metric}")

            st.bar_chart(
                chart_data,
                color=["#087f8c", "#e09f3e"],
            )

            st.subheader("Performance Comparison")

            st.dataframe(
                comparison_data[
                    ["model", "Dataset", metric_column]
                ].sort_values(["model", "Dataset"]),
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("View complete ablation results"):
                st.dataframe(
                    ablation_data,
                    use_container_width=True,
                    hide_index=True,
                )

        else:
            st.warning("PageValues ablation or baseline results are missing.")

        st.divider()

        # --------------------------------------------------
        # 4. INTERACTIVE STRATIFIED 5-FOLD CROSS-VALIDATION
        # --------------------------------------------------

        st.header("Stratified 5-Fold Cross-Validation")

        st.write(
            "Evaluate model stability across five stratified folds. "
            "Values are reported as mean ± standard deviation."
        )

        cv_file = ADVANCED_PATH / "stratified_5fold_cv.csv"

        if cv_file.exists():
            cv_data = pd.read_csv(cv_file)

            metric_options = {
                "Accuracy": ("accuracy_mean", "accuracy_std"),
                "Precision": ("precision_mean", "precision_std"),
                "Recall": ("recall_mean", "recall_std"),
                "F1 Score": ("f1_mean", "f1_std"),
                "ROC-AUC": ("roc_auc_mean", "roc_auc_std"),
                "PR-AUC": ("pr_auc_mean", "pr_auc_std"),
            }

            selected_metric = st.selectbox(
                "Select cross-validation metric",
                list(metric_options.keys()),
                index=3,
                key="cv_metric",
            )

            mean_column, std_column = metric_options[selected_metric]

            chart_data = cv_data[
                ["model", mean_column]
            ].set_index("model")

            st.subheader(f"Mean {selected_metric} Across Five Folds")

            st.bar_chart(
                chart_data,
                color="#087f8c",
            )

            best_model = cv_data.loc[cv_data[mean_column].idxmax()]

            col1, col2 = st.columns(2)

            col1.metric(
                "Best Performing Model",
                best_model["model"],
            )

            col2.metric(
                f"Highest Mean {selected_metric}",
                f"{best_model[mean_column]:.4f}",
            )

            st.subheader("Cross-Validation Results")

            display_data = cv_data[["model", mean_column, std_column]].copy()

            display_data[f"{selected_metric} (Mean ± Std)"] = (
                display_data[mean_column].map(lambda x: f"{x:.4f}")
                + " ± "
                + display_data[std_column].map(lambda x: f"{x:.4f}")
            )

            display_data = display_data[
                ["model", f"{selected_metric} (Mean ± Std)"]
            ]

            st.dataframe(
                display_data,
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("View complete cross-validation results"):
                st.dataframe(
                    cv_data,
                    use_container_width=True,
                    hide_index=True,
                )

        else:
            st.warning("Cross-validation results are missing.")

        st.divider()

        # --------------------------------------------------
        # 5. INTERACTIVE THRESHOLD OPTIMIZATION
        # --------------------------------------------------

        st.header("5. Threshold Optimization")

        st.write(
            "Explore how changing the classification threshold "
            "affects precision, recall, and F1 score."
        )

        threshold_file = ADVANCED_PATH / "threshold_search.csv"

        if threshold_file.exists():
            threshold_data = pd.read_csv(threshold_file)
            threshold_data = threshold_data.sort_values("threshold")

            selected_threshold = st.slider(
                "Classification Threshold",
                min_value=float(threshold_data["threshold"].min()),
                max_value=float(threshold_data["threshold"].max()),
                value=0.50,
                step=0.01,
                format="%.2f",
            )

            selected_row = threshold_data.iloc[
                (threshold_data["threshold"] - selected_threshold)
                .abs()
                .argmin()
            ]

            actual_threshold = selected_row["threshold"]

            st.caption(
                f"Showing results for evaluated threshold: "
                f"{actual_threshold:.2f}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Precision",
                f"{selected_row['precision']:.4f}",
            )

            col2.metric(
                "Recall",
                f"{selected_row['recall']:.4f}",
            )

            col3.metric(
                "F1 Score",
                f"{selected_row['f1']:.4f}",
            )

            st.subheader("Performance Across Thresholds")

            chart_data = threshold_data.set_index("threshold")[
                ["precision", "recall", "f1"]
            ]

            st.line_chart(chart_data)

            st.subheader("Selected Threshold Results")

            st.dataframe(
                selected_row.to_frame().T,
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.warning("Threshold search results were not found.")

        with st.expander("View complete threshold search results"):
            show_csv(
                "threshold_search.csv",
                "All Evaluated Thresholds",
            )

        threshold_summary_file = ADVANCED_PATH / "threshold_summary.json"

        if threshold_summary_file.exists():
            with st.expander("View original threshold summary"):
                with open(
                    threshold_summary_file,
                    "r",
                    encoding="utf-8",
                ) as file:
                    threshold_summary = json.load(file)

                st.json(threshold_summary)

        st.divider()

        # --------------------------------------------------
        # 6. INTERACTIVE PERMUTATION IMPORTANCE
        # --------------------------------------------------

        st.header("Permutation Feature Importance")
        st.write(
            "Explore how much each feature contributes to the model's predictive "
            "performance. Higher values indicate greater importance."
        )

        permutation_file = ADVANCED_PATH / "permutation_importance.csv"

        if permutation_file.exists():
            importance_data = pd.read_csv(permutation_file)

            importance_data = importance_data.sort_values(
                "importance_mean", ascending=False
            )

            if not importance_data.empty:
                max_features = len(importance_data)

                top_n = st.slider(
                    "Number of top features to display",
                    min_value=1,
                    max_value=max_features,
                    value=min(10, max_features),
                    step=1,
                )

                top_features = (
                    importance_data.head(top_n)
                    .sort_values("importance_mean", ascending=True)
                )

                most_important = importance_data.iloc[0]

                col1, col2 = st.columns(2)

                col1.metric(
                    "Most Important Feature",
                    most_important["feature"],
                )

                col2.metric(
                    "Importance Mean",
                    f"{most_important['importance_mean']:.4f}",
                )

                st.subheader(f"Top {top_n} Feature Importances")

                st.bar_chart(
                    top_features,
                    x="importance_mean",
                    y="feature",
                    horizontal=True,
                    color="#087f8c",
                )

                st.subheader("Feature Importance Details")

                display_data = importance_data.head(top_n).copy()
                display_data.columns = [
                    "Feature",
                    "Mean Importance",
                    "Standard Deviation",
                ]

                st.dataframe(
                    display_data,
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander("View complete feature importance results"):
                    st.dataframe(
                        importance_data,
                        use_container_width=True,
                        hide_index=True,
                    )

                image_file = ADVANCED_PATH / "permutation_importance.png"

                if image_file.exists():
                    with st.expander("View original experiment visualization"):
                        st.image(
                            str(image_file),
                            caption="Original Permutation Importance Results",
                            use_container_width=True,
                        )
        else:
            st.warning("Permutation importance results are missing.")

        st.divider()

        # --------------------------------------------------
        # ADDITIONAL EXPERIMENT VISUALIZATIONS
        # --------------------------------------------------

        st.header("Additional Experiment Visualizations")

        with st.expander("View model confusion matrices"):
            show_image(
                "confusion_matrices.png",
                "Confusion matrices for the evaluated models.",
            )

        st.success(
            "Advanced experiment results loaded from the "
            "existing project outputs."
        )
