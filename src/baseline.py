import os
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# Ensure src/ is importable regardless of current working directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from audit import load_and_split_data, compute_fairness_metrics


def resolve_data_path():
    for candidate in [
        os.path.join(PROJECT_ROOT, "data", "adult.xlsx"),
        os.path.join(PROJECT_ROOT, "adult.xlsx"),
        "data/adult.xlsx",
        "adult.xlsx",
    ]:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("Could not locate adult.xlsx in data/ or project root.")


def build_logistic_pipeline(feature_df, random_state=42):
    """Builds a leak-free preprocessing + Logistic Regression pipeline."""
    num_cols = feature_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = feature_df.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    return Pipeline([
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])


def run_baseline(seed=42):
    data_path = resolve_data_path()
    output_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(output_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data(
        filepath=data_path, test_size=0.20, random_state=seed
    )

    clf = build_logistic_pipeline(X_train, random_state=seed)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    perf_df = pd.DataFrame([
        {
            "Model": "Baseline_Unmodified",
            "Seed": seed,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1_Score": round(float(f1_score(y_test, y_pred)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        }
    ])

    fairness_df = pd.DataFrame([
        compute_fairness_metrics(X_test["sex"], y_pred, "Male", "Female"),
        compute_fairness_metrics(X_test["race"], y_pred, "White", "Black"),
        compute_fairness_metrics(X_test["race"], y_pred, "White", None),
    ])

    print("=" * 65)
    print(f"UNMODIFIED BASELINE TEST RESULTS (Seed = {seed}, Test n = {len(X_test)})")
    print("=" * 65)
    print("\n[1] Predictive Performance Metrics:")
    print(perf_df.to_string(index=False))

    print("\n[2] Post-Prediction Fairness Metrics (Model Outputs):")
    print(fairness_df.to_string(index=False))

    perf_path = os.path.join(output_dir, f"baseline_seed{seed}_metrics.csv")
    fair_path = os.path.join(output_dir, f"baseline_seed{seed}_fairness.csv")
    perf_df.to_csv(perf_path, index=False)
    fairness_df.to_csv(fair_path, index=False)
    print(f"\nSaved baseline artifacts to:\n  - {perf_path}\n  - {fair_path}")


if __name__ == "__main__":
    run_baseline(seed=42)