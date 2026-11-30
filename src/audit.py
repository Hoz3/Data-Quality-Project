import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_split_data(filepath="data/adult.xlsx", test_size=0.20, random_state=42):
    """Loads the Data sheet from adult.xlsx and performs a strict stratified split."""
    xls = pd.ExcelFile(filepath)
    df = pd.read_excel(xls, sheet_name="Data")

    # Strip leading/trailing whitespace from categorical columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # Binary target encoding: >50K = 1 (favorable), <=50K = 0 (unfavorable)
    df["target"] = (df["income"] == ">50K").astype(int)

    X = df.drop(columns=["income", "target"])
    y = df["target"]

    # Strict 80/20 stratified split BEFORE any preprocessing or auditing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def compute_fairness_metrics(protected_series, outcome_series, privileged_val, unprivileged_val=None):
    """
    Computes Statistical Parity Difference (SPD) and Disparate Impact (DI) using NumPy.
    SPD = P(Y=1 | unprivileged) - P(Y=1 | privileged)   [Ideal = 0.0]
    DI  = P(Y=1 | unprivileged) / P(Y=1 | privileged)   [Ideal = 1.0; >= 0.80 four-fifths rule]
    """
    s = np.asarray(protected_series)
    y = np.asarray(outcome_series, dtype=float)

    priv_mask = (s == privileged_val)
    if unprivileged_val is not None:
        unpriv_mask = (s == unprivileged_val)
        unpriv_label = str(unprivileged_val)
    else:
        unpriv_mask = (s != privileged_val)
        unpriv_label = f"Non-{privileged_val}"

    p_priv = np.mean(y[priv_mask])
    p_unpriv = np.mean(y[unpriv_mask])

    spd = p_unpriv - p_priv
    di = (p_unpriv / p_priv) if p_priv > 0 else np.nan

    return {
        "Attribute": protected_series.name,
        "Privileged": privileged_val,
        "Unprivileged": unpriv_label,
        "N_Priv": int(np.sum(priv_mask)),
        "N_Unpriv": int(np.sum(unpriv_mask)),
        "P(Y=1|Priv)": round(float(p_priv), 4),
        "P(Y=1|Unpriv)": round(float(p_unpriv), 4),
        "SPD": round(float(spd), 4),
        "DI": round(float(di), 4),
        "Passes_80pct_Rule": bool(di >= 0.80),
    }


def run_pretraining_audit(X_train, y_train, output_dir="results"):
    """Audits completeness, measurement/proxy anomalies, and group fairness on X_train."""
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 65)
    print(f"PRE-TRAINING DATA QUALITY & FAIRNESS AUDIT (Train n = {len(X_train)})")
    print("=" * 65)

    # 1. Completeness & Uniqueness Checks
    missing = X_train.isna().sum()
    missing = missing[missing > 0]
    dup_count = pd.concat([X_train, y_train], axis=1).duplicated().sum()
    top_coded = int((X_train["capital-gain"] == 99999).sum())

    print("\n[1] Data Quality Checks (Completeness, Uniqueness, Measurement):")
    for col, cnt in missing.items():
        print(f"  - Missing '{col}': {cnt} rows ({cnt / len(X_train):.2%})")
    print(f"  - Exact duplicate rows: {dup_count}")
    print(f"  - Top-coded capital-gain (== 99999): {top_coded} rows")
    print("  - Proxy/Weight columns flagged: 'relationship' (sex proxy), 'fnlwgt' (sampling weight)")

    # 2. Pre-Training Fairness Metrics (Sex and Race)
    audit_rows = [
        compute_fairness_metrics(X_train["sex"], y_train, "Male", "Female"),
        compute_fairness_metrics(X_train["race"], y_train, "White", "Black"),
        compute_fairness_metrics(X_train["race"], y_train, "White", None),
        compute_fairness_metrics(X_train["race"], y_train, "White", "Asian-Pac-Islander"),
        compute_fairness_metrics(X_train["race"], y_train, "White", "Amer-Indian-Eskimo"),
        compute_fairness_metrics(X_train["race"], y_train, "White", "Other"),
    ]

    audit_df = pd.DataFrame(audit_rows)
    print("\n[2] Pre-Training Group Fairness Audit:")
    print(audit_df.to_string(index=False))

    audit_path = os.path.join(output_dir, "pretraining_fairness_audit.csv")
    audit_df.to_csv(audit_path, index=False)
    print(f"\nSaved audit table to: {audit_path}")
    return audit_df


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    print(f"Split verified -> Train: {X_train.shape} (pos={y_train.mean():.4f}) | "
          f"Test: {X_test.shape} (pos={y_test.mean():.4f})\n")
    run_pretraining_audit(X_train, y_train)