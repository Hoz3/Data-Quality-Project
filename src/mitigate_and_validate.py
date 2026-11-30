import math
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from audit import load_and_split_data, compute_fairness_metrics
from baseline import resolve_data_path, build_logistic_pipeline

SEEDS = [42, 100, 2026, 7, 99, 123, 456, 789, 101, 202]
PROXY_AND_REDUNDANT_COLS = ["fnlwgt", "relationship", "education"]


def compute_intersectional_weights(X_train, y_train, protected_cols=("sex", "race")):
    """
    Computes pre-training statistical independence sample weights across
    intersectional (sex, race, y) groups strictly on the training split:
        w(s, r, y) = [P(S=s, R=r) * P(Y=y)] / P(S=s, R=r, Y=y)
    """
    n = len(y_train)
    meta = X_train[list(protected_cols)].copy()
    meta["_y"] = np.asarray(y_train)

    group_counts = meta.groupby(list(protected_cols)).size()
    y_counts = meta.groupby("_y").size()
    joint_counts = meta.groupby(list(protected_cols) + ["_y"]).size()

    weights = np.zeros(n, dtype=float)
    for idx, row in enumerate(meta.itertuples(index=False)):
        grp_key = row[:-1]
        y_val = row[-1]
        p_grp = group_counts[grp_key] / n
        p_y = y_counts[y_val] / n
        p_joint = joint_counts[grp_key + (y_val,)] / n
        weights[idx] = (p_grp * p_y) / p_joint

    return weights


def verify_weighted_parity(X_train, y_train, weights):
    """Confirms pre-training SPD == 0.0 and DI == 1.0 after applying sample weights."""
    y_arr = np.asarray(y_train, dtype=float)
    results = {}
    for col, priv, unpriv in [
        ("sex", "Male", "Female"),
        ("race", "White", "Black"),
        ("race", "White", None),
    ]:
        s = np.asarray(X_train[col])
        priv_mask = s == priv
        unpriv_mask = (s == unpriv) if unpriv is not None else (s != priv)
        p_priv = np.average(y_arr[priv_mask], weights=weights[priv_mask])
        p_unpriv = np.average(y_arr[unpriv_mask], weights=weights[unpriv_mask])
        label = f"{col}:{unpriv or 'Non-' + priv}"
        results[label] = {
            "Weighted_SPD": round(float(p_unpriv - p_priv), 6),
            "Weighted_DI": round(float(p_unpriv / p_priv), 6),
        }
    return results


def _betacf(a, b, x):
    max_it, eps, fpmin = 200, 3.0e-14, 1.0e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = fpmin if abs(d) < fpmin else d
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def paired_ttest(mitigated_vals, baseline_vals):
    """Exact two-sided paired Student's t-test implemented in pure NumPy/math."""
    diff = np.asarray(mitigated_vals, dtype=float) - np.asarray(baseline_vals, dtype=float)
    n = len(diff)
    df = n - 1
    mean_d = np.mean(diff)
    sd_d = np.std(diff, ddof=1)
    if sd_d == 0:
        return 0.0, 1.0
    t_stat = mean_d / (sd_d / np.sqrt(n))
    x = df / (df + t_stat ** 2)
    p_val = _betainc_reg(0.5 * df, 0.5, x)
    return float(t_stat), float(p_val)


def run_multiseed_validation():
    data_path = resolve_data_path()
    output_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(output_dir, exist_ok=True)

    # Verify pre-training parity restoration on Seed 42
    X_tr42, _, y_tr42, _ = load_and_split_data(filepath=data_path, random_state=42)
    w42 = compute_intersectional_weights(X_tr42, y_tr42)
    parity_check = verify_weighted_parity(X_tr42, y_tr42, w42)

    print("=" * 75)
    print("PRE-TRAINING MITIGATION CHECK (Seed 42 Weighted Training Data)")
    print("=" * 75)
    for group_label, vals in parity_check.items():
        print(f"  {group_label:<18} -> Weighted SPD = {vals['Weighted_SPD']:.4f}, Weighted DI = {vals['Weighted_DI']:.4f}")

    raw_records = []
    for seed in SEEDS:
        X_train, X_test, y_train, y_test = load_and_split_data(
            filepath=data_path, test_size=0.20, random_state=seed
        )

        # Model A: Unmodified Baseline
        base_pipe = build_logistic_pipeline(X_train, random_state=seed)
        base_pipe.fit(X_train, y_train)
        y_pred_base = base_pipe.predict(X_test)
        y_prob_base = base_pipe.predict_proba(X_test)[:, 1]

        # Model B: Proxy Sanitization + Intersectional Reweighting
        X_train_mit = X_train.drop(columns=PROXY_AND_REDUNDANT_COLS)
        X_test_mit = X_test.drop(columns=PROXY_AND_REDUNDANT_COLS)
        sample_weights = compute_intersectional_weights(X_train, y_train)

        mit_pipe = build_logistic_pipeline(X_train_mit, random_state=seed)
        mit_pipe.fit(X_train_mit, y_train, model__sample_weight=sample_weights)
        y_pred_mit = mit_pipe.predict(X_test_mit)
        y_prob_mit = mit_pipe.predict_proba(X_test_mit)[:, 1]

        for model_name, y_pred, y_prob in [
            ("Baseline", y_pred_base, y_prob_base),
            ("Mitigated", y_pred_mit, y_prob_mit),
        ]:
            sex_m = compute_fairness_metrics(X_test["sex"], y_pred, "Male", "Female")
            race_bw = compute_fairness_metrics(X_test["race"], y_pred, "White", "Black")
            race_nw = compute_fairness_metrics(X_test["race"], y_pred, "White", None)

            raw_records.append({
                "Seed": seed,
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred),
                "Recall": recall_score(y_test, y_pred),
                "F1_Score": f1_score(y_test, y_pred),
                "ROC_AUC": roc_auc_score(y_test, y_prob),
                "Sex_SPD": sex_m["SPD"],
                "Sex_DI": sex_m["DI"],
                "Race_BW_SPD": race_bw["SPD"],
                "Race_BW_DI": race_bw["DI"],
                "Race_NW_SPD": race_nw["SPD"],
                "Race_NW_DI": race_nw["DI"],
            })

    raw_df = pd.DataFrame(raw_records)
    base_df = raw_df[raw_df["Model"] == "Baseline"].sort_values("Seed").reset_index(drop=True)
    mit_df = raw_df[raw_df["Model"] == "Mitigated"].sort_values("Seed").reset_index(drop=True)

    metrics = [
        "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC",
        "Sex_SPD", "Sex_DI", "Race_BW_SPD", "Race_BW_DI", "Race_NW_SPD", "Race_NW_DI",
    ]

    # t critical value for 95% CI with df = 9 (10 seeds) is 2.2622
    t_crit = 2.2622
    n_seeds = len(SEEDS)

    summary_rows = []
    for m in metrics:
        b = base_df[m].to_numpy()
        mit = mit_df[m].to_numpy()
        diff = mit - b
        t_stat, p_val = paired_ttest(mit, b)
        ci_half = t_crit * (np.std(diff, ddof=1) / np.sqrt(n_seeds))

        summary_rows.append({
            "Metric": m,
            "Baseline_Mean": round(float(np.mean(b)), 4),
            "Baseline_SD": round(float(np.std(b, ddof=1)), 4),
            "Mitigated_Mean": round(float(np.mean(mit)), 4),
            "Mitigated_SD": round(float(np.std(mit, ddof=1)), 4),
            "Mean_Delta": round(float(np.mean(diff)), 4),
            "Delta_95CI": f"[{np.mean(diff) - ci_half:+.4f}, {np.mean(diff) + ci_half:+.4f}]",
            "t_stat": round(t_stat, 2),
            "p_value": f"{p_val:.2e}",
        })

    summary_df = pd.DataFrame(summary_rows)

    print("\n" + "=" * 95)
    print("10-SEED VALIDATION SUMMARY: BASELINE VS. MITIGATED FRAMEWORK (Mean +/- SD & Paired t-test)")
    print("=" * 95)
    print(summary_df.to_string(index=False))

    raw_path = os.path.join(output_dir, "multiseed_raw_runs.csv")
    sum_path = os.path.join(output_dir, "multiseed_validation_summary.csv")
    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(sum_path, index=False)
    print(f"\nSaved validation tables to:\n  - {raw_path}\n  - {sum_path}")


if __name__ == "__main__":
    run_multiseed_validation()