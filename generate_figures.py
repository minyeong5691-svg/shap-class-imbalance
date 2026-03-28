"""
Generate all figures for the XAI + Class Imbalance paper.
Outputs PDF and PNG to figures/ directory.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

OUT = Path("figures")
df = pd.read_csv("results/results_full.csv")
rq1 = df[df["strategy"] == "none"]
rq2 = df[df["strategy"] != "none"]

METRICS = {
    "rank_stability": "Rank Stability",
    "topk_overlap": "Top-K Overlap",
    "magnitude_consistency": "Magnitude Consistency",
    "direction_fidelity": "Direction Fidelity",
    "value_divergence": "Value Divergence",
}
METRIC_KEYS = list(METRICS.keys())

RATIOS = [1, 2, 5, 10, 20, 50, 100]
MODELS_ORDER = ["xgboost", "lightgbm", "random_forest", "catboost", "logistic_regression", "decision_tree"]
MODEL_LABELS = {
    "xgboost": "XGBoost", "lightgbm": "LightGBM",
    "random_forest": "Random Forest", "catboost": "CatBoost",
    "logistic_regression": "Logistic Reg.", "decision_tree": "Decision Tree",
}
STRAT_ORDER = ["class_weight", "smote_enn", "smote", "adasyn", "random_undersampling"]
STRAT_LABELS = {
    "class_weight": "Class Weight", "smote_enn": "SMOTE+ENN",
    "smote": "SMOTE", "adasyn": "ADASYN",
    "random_undersampling": "Random US",
}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  Saved {name}")


# ============================================================
# Fig 2: Five-dimensional stability degradation curves
# ============================================================
def fig2_degradation_curves():
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()

    for i, (key, label) in enumerate(METRICS.items()):
        ax = axes[i]
        grouped = rq1.groupby("ratio")[key].agg(["mean", "std"])
        ratios = grouped.index.values
        means = grouped["mean"].values
        stds = grouped["std"].values

        ax.errorbar(range(len(ratios)), means, yerr=stds, marker='o',
                     capsize=3, linewidth=2, markersize=5, color='#2166ac')
        ax.fill_between(range(len(ratios)), means - stds, means + stds, alpha=0.15, color='#2166ac')
        ax.set_xticks(range(len(ratios)))
        ax.set_xticklabels([f"1:{r}" for r in ratios], rotation=45)
        ax.set_title(label, fontweight='bold')
        ax.set_xlabel("Imbalance Ratio")
        ax.set_ylabel(label)
        if key != "value_divergence":
            ax.set_ylim(-0.05, 1.15)
        ax.grid(True, alpha=0.3)

    # Remove empty 6th subplot
    axes[5].set_visible(False)
    fig.tight_layout()
    save(fig, "Fig2")


# ============================================================
# Fig 3: Heatmap — Rank Stability by Model × Ratio
# ============================================================
def fig3_model_heatmap():
    pivot = rq1.pivot_table(values="rank_stability", index="model", columns="ratio", aggfunc="mean")
    pivot = pivot.reindex(MODELS_ORDER)
    pivot.index = [MODEL_LABELS.get(m, m) for m in pivot.index]

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0.4, vmax=1.0, aspect='auto')

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"1:{int(c)}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Imbalance Ratio")
    ax.set_title("Rank Stability by Model and Imbalance Ratio", fontweight='bold')

    # Annotate
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.65 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Rank Stability (Spearman rho)")
    fig.tight_layout()
    save(fig, "Fig3")


# ============================================================
# Fig 4: Heatmap — Rank Stability by Dataset × Ratio
# ============================================================
def fig4_dataset_heatmap():
    pivot = rq1.pivot_table(values="rank_stability", index="dataset", columns="ratio", aggfunc="mean")
    # Sort by mean rank stability
    pivot = pivot.reindex(pivot.mean(axis=1).sort_values(ascending=False).index)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect='auto')

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"1:{int(c)}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Imbalance Ratio")
    ax.set_title("Rank Stability by Dataset and Imbalance Ratio", fontweight='bold')

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=color)
            else:
                ax.text(j, i, "-", ha="center", va="center", fontsize=7.5, color="gray")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Rank Stability (Spearman rho)")
    fig.tight_layout()
    save(fig, "Fig4")


# ============================================================
# Fig 5: Mitigation strategy comparison (grouped bar)
# ============================================================
def fig5_mitigation_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a) Rank Stability by strategy (overall)
    ax = axes[0]
    strat_means = rq2.groupby("strategy")["rank_stability"].agg(["mean", "std"]).reindex(STRAT_ORDER)
    colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#fddbc7']
    bars = ax.bar(range(len(STRAT_ORDER)), strat_means["mean"], yerr=strat_means["std"],
                  capsize=4, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(STRAT_ORDER)))
    ax.set_xticklabels([STRAT_LABELS[s] for s in STRAT_ORDER], rotation=30, ha='right')
    ax.set_ylabel("Rank Stability")
    ax.set_title("(a) Overall Rank Stability by Strategy", fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y', alpha=0.3)

    # Add baseline reference line
    none_at_worst = rq1[rq1["ratio"] > 1].groupby(["dataset", "model"])["rank_stability"].last().mean()
    ax.axhline(y=none_at_worst, color='red', linestyle='--', linewidth=1, label=f"No mitigation ({none_at_worst:.2f})")
    ax.legend(loc='upper right')

    # (b) Strategy × Model heatmap
    ax = axes[1]
    pivot = rq2.pivot_table(values="rank_stability", index="strategy", columns="model", aggfunc="mean")
    pivot = pivot.reindex(STRAT_ORDER)
    pivot.columns = [MODEL_LABELS.get(m, m) for m in pivot.columns]
    pivot.index = [STRAT_LABELS.get(s, s) for s in pivot.index]

    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0.3, vmax=0.9, aspect='auto')
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("(b) Rank Stability: Strategy x Model", fontweight='bold')

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)

    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    save(fig, "Fig5")


# ============================================================
# Fig 6: RQ3 — Metric sensitivity comparison
# ============================================================
def fig6_metric_sensitivity():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a) Degradation rate per metric (normalized)
    ax = axes[0]
    from scipy import stats as sp_stats

    slopes = {}
    for key in METRIC_KEYS:
        sub = rq1.groupby("ratio")[key].mean().reset_index()
        log_r = np.log10(sub["ratio"].values + 1)
        vals = sub[key].values
        # Normalize to [0,1] degradation
        if key == "value_divergence":
            vals = 1 - vals / vals.max()  # invert so higher = worse
        slope, _, r, _, _ = sp_stats.linregress(log_r, vals)
        slopes[key] = abs(slope)

    keys_sorted = sorted(slopes.keys(), key=lambda k: slopes[k], reverse=True)
    labels_sorted = [METRICS[k] for k in keys_sorted]
    vals_sorted = [slopes[k] for k in keys_sorted]

    colors = ['#d73027', '#fc8d59', '#fee090', '#91bfdb', '#4575b4']
    ax.barh(range(len(keys_sorted)), vals_sorted, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(keys_sorted)))
    ax.set_yticklabels(labels_sorted)
    ax.set_xlabel("Absolute Degradation Rate (|slope| vs log ratio)")
    ax.set_title("(a) Metric Degradation Rate", fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, axis='x', alpha=0.3)

    # (b) CV comparison
    ax = axes[1]
    rq1_imb = rq1[rq1["ratio"] > 1]
    cvs = {}
    for key in METRIC_KEYS:
        vals = rq1_imb[key]
        cv = vals.std() / abs(vals.mean()) if abs(vals.mean()) > 0 else 0
        cvs[key] = cv

    keys_sorted2 = sorted(cvs.keys(), key=lambda k: cvs[k], reverse=True)
    labels_sorted2 = [METRICS[k] for k in keys_sorted2]
    vals_sorted2 = [cvs[k] for k in keys_sorted2]

    ax.barh(range(len(keys_sorted2)), vals_sorted2, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(keys_sorted2)))
    ax.set_yticklabels(labels_sorted2)
    ax.set_xlabel("Coefficient of Variation (CV)")
    ax.set_title("(b) Metric Variability (CV)", fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, axis='x', alpha=0.3)

    fig.tight_layout()
    save(fig, "Fig6")


# ============================================================
# Run all
# ============================================================
if __name__ == "__main__":
    print("Generating figures...")
    fig2_degradation_curves()
    fig3_model_heatmap()
    fig4_dataset_heatmap()
    fig5_mitigation_comparison()
    fig6_metric_sensitivity()
    print("All figures generated!")
