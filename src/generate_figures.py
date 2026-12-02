import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#222222"
plt.rcParams["axes.linewidth"] = 0.9


def generate_fig1_pipeline(out_path):
    """Generates Fig. 1: End-to-End Knowledge Discovery & Bias Mitigation Pipeline."""
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, dq_tag, fill="#FAFAFA", tag_fill="#E6E6E6"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fill, edgecolor="#222222", linewidth=1.3
        )
        ax.add_patch(box)

        header_h = 0.34
        header = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="#2B2B2B", edgecolor="#222222", linewidth=1.1
        )
        ax.add_patch(header)
        ax.text(x + w / 2, y + h - header_h / 2, title, color="white",
                fontsize=8.5, fontweight="bold", ha="center", va="center")

        ax.text(x + w / 2, y + (h - header_h + 0.32) / 2, body, color="#111111",
                fontsize=7.6, ha="center", va="center", linespacing=1.32)

        tag_h = 0.28
        tag = FancyBboxPatch(
            (x + 0.08, y + 0.06), w - 0.16, tag_h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=tag_fill, edgecolor="#555555", linewidth=0.8
        )
        ax.add_patch(tag)
        ax.text(x + w / 2, y + 0.06 + tag_h / 2, dq_tag, color="#111111",
                fontsize=7.0, fontweight="bold", ha="center", va="center")

    def draw_arrow(start, end, label="", label_offset=(0, 0.12)):
        arrow = FancyArrowPatch(
            start, end,
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color="#222222", linewidth=1.3
        )
        ax.add_patch(arrow)
        if label:
            mx = (start[0] + end[0]) / 2 + label_offset[0]
            my = (start[1] + end[1]) / 2 + label_offset[1]
            ax.text(mx, my, label, fontsize=7.2, fontweight="bold", color="#222222", ha="center", va="center")

    w, h = 3.15, 1.85
    y_top, y_bot = 2.95, 0.35
    x1, x2, x3 = 0.25, 3.92, 7.60

    draw_box(
        x1, y_top, w, h,
        "1. Data Ingestion & Schema Check",
        "• Load adult.xlsx (32,561 rows, 15 cols)\n"
        "• Strip string whitespace\n"
        "• Encode target (>50K -> 1; <=50K -> 0)",
        "DQ Link: Completeness & Consistency"
    )
    draw_box(
        x2, y_top, w, h,
        "2. Leak-Free Stratified Split",
        "• 80% Train (26,048) / 20% Test (6,513)\n"
        "• Stratified on target (24.08% pos.)\n"
        "• Isolate X_test prior to all transforms",
        "DQ Link: Prevents Evaluation Leakage"
    )
    draw_box(
        x3, y_top, w, h,
        "3. Pre-Training Fairness Audit",
        "• Flag missing values, 16 duplicates,\n"
        "  and top-coded capital-gain (99999)\n"
        "• Compute baseline SPD & DI (Sex, Race)",
        "DQ Link: Representativeness & Accuracy"
    )
    draw_box(
        x3, y_bot, w, h,
        "4. Pre-Training Bias Mitigation",
        "• Drop proxies: relationship, fnlwgt,\n"
        "  and redundant education\n"
        "• Intersectional reweighting w(s, r, y)",
        "DQ Link: Sampling & Measurement Bias",
        fill="#F0F0F0", tag_fill="#D9D9D9"
    )
    draw_box(
        x2, y_bot, w, h,
        "5. Controlled Model Training",
        "• Fit median/mode imputer, scaler,\n"
        "  and one-hot encoder on X_train only\n"
        "• Train Baseline vs. Weighted LogReg",
        "DQ Link: Reproducible Modeling",
        fill="#F0F0F0", tag_fill="#D9D9D9"
    )
    draw_box(
        x1, y_bot, w, h,
        "6. 10-Seed Statistical Validation",
        "• Evaluate isolated X_test across 10 seeds\n"
        "• Compare F1, ROC-AUC, SPD, and DI\n"
        "• Paired t-tests & 95% CIs",
        "DQ Link: Stability & Calibrated Rigor",
        fill="#F0F0F0", tag_fill="#D9D9D9"
    )

    draw_arrow((x1 + w + 0.05, y_top + h / 2), (x2 - 0.05, y_top + h / 2))
    draw_arrow((x2 + w + 0.05, y_top + h / 2), (x3 - 0.05, y_top + h / 2))
    draw_arrow((x3 + w / 2, y_top - 0.05), (x3 + w / 2, y_bot + h + 0.05), label="Train Only", label_offset=(0.55, 0.0))
    draw_arrow((x3 - 0.05, y_bot + h / 2), (x2 + w + 0.05, y_bot + h / 2))
    draw_arrow((x2 - 0.05, y_bot + h / 2), (x1 + w + 0.05, y_bot + h / 2))

    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_fig2_comparison(out_path):
    """Generates Fig. 2: Grayscale-Readable Comparison Chart from 10-seed CSV."""
    csv_path = os.path.join(RESULTS_DIR, "multiseed_validation_summary.csv")
    if os.path.exists(csv_path):
        df_sum = pd.read_csv(csv_path).set_index("Metric")
        fair_keys = ["Sex_DI", "Race_BW_DI", "Race_NW_DI"]
        util_keys = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
        base_di_means = [df_sum.loc[k, "Baseline_Mean"] for k in fair_keys]
        base_di_sds   = [df_sum.loc[k, "Baseline_SD"] for k in fair_keys]
        mit_di_means  = [df_sum.loc[k, "Mitigated_Mean"] for k in fair_keys]
        mit_di_sds    = [df_sum.loc[k, "Mitigated_SD"] for k in fair_keys]

        base_u_means = [df_sum.loc[k, "Baseline_Mean"] for k in util_keys]
        base_u_sds   = [df_sum.loc[k, "Baseline_SD"] for k in util_keys]
        mit_u_means  = [df_sum.loc[k, "Mitigated_Mean"] for k in util_keys]
        mit_u_sds    = [df_sum.loc[k, "Mitigated_SD"] for k in util_keys]
    else:
        base_di_means, base_di_sds = [0.2863, 0.3957, 0.5362], [0.0233, 0.0325, 0.0379]
        mit_di_means, mit_di_sds   = [0.5042, 0.6732, 0.7357], [0.0374, 0.0643, 0.0662]
        base_u_means, base_u_sds   = [0.8521, 0.7377, 0.5988, 0.6610, 0.9049], [0.0040, 0.0131, 0.0102, 0.0087, 0.0030]
        mit_u_means, mit_u_sds     = [0.8457, 0.7380, 0.5566, 0.6345, 0.8901], [0.0025, 0.0090, 0.0115, 0.0075, 0.0039]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.5), dpi=300,
        gridspec_kw={"width_ratios": [1.05, 1.35]}
    )
    width = 0.35

    # Panel (a): Fairness Metrics
    fair_labels = ["Sex\n(Female/Male)", "Race\n(Black/White)", "Race\n(Non-White/White)"]
    x_a = np.arange(len(fair_labels))
    r1_a = ax1.bar(
        x_a - width / 2, base_di_means, width, yerr=base_di_sds, capsize=3.5,
        label="Unmodified Baseline", color="#CCCCCC", edgecolor="#111111", linewidth=1.0, hatch="//",
        error_kw={"elinewidth": 1.0, "ecolor": "#111111"}
    )
    r2_a = ax1.bar(
        x_a + width / 2, mit_di_means, width, yerr=mit_di_sds, capsize=3.5,
        label="Mitigated (Sanitized + Reweighted)", color="#3B3B3B", edgecolor="#111111", linewidth=1.0,
        error_kw={"elinewidth": 1.0, "ecolor": "#111111"}
    )
    ax1.axhline(0.80, color="#111111", linestyle="--", linewidth=1.2, label="Four-Fifths Threshold (DI = 0.80)")
    ax1.set_ylabel("Disparate Impact (DI)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Group Fairness Comparison (Higher = Fairer)", fontsize=10, fontweight="bold", pad=10)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(fair_labels, fontsize=8.5)
    ax1.set_ylim(0, 1.15)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, color="#666666")
    ax1.set_axisbelow(True)

    for rect, sd in zip(r1_a, base_di_sds):
        h_val = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h_val + sd + 0.02, f"{h_val:.2f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")
    for rect, sd in zip(r2_a, mit_di_sds):
        h_val = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h_val + sd + 0.02, f"{h_val:.2f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, edgecolor="#444444")

    # Panel (b): Predictive Utility Metrics
    util_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x_b = np.arange(len(util_labels))
    r1_b = ax2.bar(
        x_b - width / 2, base_u_means, width, yerr=base_u_sds, capsize=3.5,
        label="Unmodified Baseline", color="#CCCCCC", edgecolor="#111111", linewidth=1.0, hatch="//",
        error_kw={"elinewidth": 1.0, "ecolor": "#111111"}
    )
    r2_b = ax2.bar(
        x_b + width / 2, mit_u_means, width, yerr=mit_u_sds, capsize=3.5,
        label="Mitigated (Sanitized + Reweighted)", color="#3B3B3B", edgecolor="#111111", linewidth=1.0,
        error_kw={"elinewidth": 1.0, "ecolor": "#111111"}
    )
    ax2.set_ylabel("Score (0.00 - 1.00)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Predictive Utility Comparison (10-Seed Mean ± SD)", fontsize=10, fontweight="bold", pad=10)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(util_labels, fontsize=8.5)
    ax2.set_ylim(0, 1.15)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, color="#666666")
    ax2.set_axisbelow(True)

    for rect, sd in zip(r1_b, base_u_sds):
        h_val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h_val + sd + 0.018, f"{h_val:.3f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111")
    for rect, sd in zip(r2_b, mit_u_sds):
        h_val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h_val + sd + 0.018, f"{h_val:.3f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.3, frameon=True, edgecolor="#444444")

    plt.tight_layout(pad=1.0)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_fig1_pipeline(os.path.join(RESULTS_DIR, "fig1_pipeline_diagram.png"))
    generate_fig2_comparison(os.path.join(RESULTS_DIR, "fig2_grayscale_comparison.png"))