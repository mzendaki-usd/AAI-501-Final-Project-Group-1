"""Exploratory Data Analysis (EDA) for UCI HAR Smartphone Sensor Data.

Generates publication-ready figures (`reports/figures/`) and APA-ready
summary tables (`reports/tables/`) to guide downstream modeling:
- Baseline Multiclass Logistic Regression
- Advanced Random Forest & Feature Importance / Reduced-Feature Analysis
- Unsupervised PCA & K-Means Clustering

Leakage-Prevention Policy:
    Structural split balance (activity counts across train vs. test) is
    verified across both splits. All distributional, correlation, ANOVA
    separability, subject-shift, centroid-distance, and PCA analyses are
    computed STRICTLY on the training split (`n = 7,352`, 21 subjects) so
    that the held-out test split (`n = 2,947`, 9 unseen subjects) remains
    untouched for final evaluation.

Usage:
    python -m src.eda
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

from src.data_prep import (
    ACTIVITY_ORDER,
    DEFAULT_DATA_DIR,
    DYNAMIC_ACTIVITIES,
    HARDataset,
    PROJECT_ROOT,
    export_prepared_artifacts,
    load_har_dataset,
)

matplotlib.use("Agg")

DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

# Colorblind-safe Okabe-Ito inspired palette distinguishing dynamic vs static
ACTIVITY_PALETTE: Dict[str, str] = {
    "WALKING": "#0072B2",
    "WALKING_UPSTAIRS": "#56B4E9",
    "WALKING_DOWNSTAIRS": "#009E73",
    "SITTING": "#E69F00",
    "STANDING": "#D55E00",
    "LAYING": "#CC79A7",
}

SHORT_LABELS: Dict[str, str] = {
    "WALKING": "Walking",
    "WALKING_UPSTAIRS": "Upstairs",
    "WALKING_DOWNSTAIRS": "Downstairs",
    "SITTING": "Sitting",
    "STANDING": "Standing",
    "LAYING": "Laying",
}


def configure_plot_style() -> None:
    """Apply consistent publication-quality matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def compute_class_distribution(dataset: HARDataset) -> pd.DataFrame:
    """Compute activity counts, percentages, and regime tags by split.

    Args:
        dataset: Loaded `HARDataset`.

    Returns:
        Summary DataFrame ordered by `ACTIVITY_ORDER`.
    """
    train_counts = dataset.y_train_labels.value_counts()
    test_counts = dataset.y_test_labels.value_counts()
    rows = []
    for activity in ACTIVITY_ORDER:
        n_tr = int(train_counts.get(activity, 0))
        n_te = int(test_counts.get(activity, 0))
        n_tot = n_tr + n_te
        regime = "Dynamic" if activity in DYNAMIC_ACTIVITIES else "Static"
        rows.append(
            {
                "activity": activity,
                "regime": regime,
                "train_count": n_tr,
                "train_pct": round(100.0 * n_tr / len(dataset.y_train), 2),
                "test_count": n_te,
                "test_pct": round(100.0 * n_te / len(dataset.y_test), 2),
                "total_count": n_tot,
                "total_pct": round(
                    100.0 * n_tot
                    / (len(dataset.y_train) + len(dataset.y_test)),
                    2,
                ),
            }
        )
    return pd.DataFrame(rows)


def compute_subject_summary(dataset: HARDataset) -> pd.DataFrame:
    """Compute per-participant window counts across activities.

    Args:
        dataset: Loaded `HARDataset`.

    Returns:
        DataFrame with one row per subject (all 30 volunteers).
    """
    records = []
    for split_name, subjects, labels in (
        ("Train", dataset.subject_train, dataset.y_train_labels),
        ("Test", dataset.subject_test, dataset.y_test_labels),
    ):
        ct = pd.crosstab(subjects, labels).reindex(
            columns=ACTIVITY_ORDER, fill_value=0
        )
        for subj_id, row in ct.iterrows():
            entry: Dict[str, object] = {
                "subject_id": int(subj_id),
                "split": split_name,
                "total_windows": int(row.sum()),
            }
            for act in ACTIVITY_ORDER:
                entry[act] = int(row[act])
            records.append(entry)
    return (
        pd.DataFrame(records)
        .sort_values("subject_id")
        .reset_index(drop=True)
    )


def compute_feature_stats_train(dataset: HARDataset) -> pd.DataFrame:
    """Compute descriptive statistics on `X_train` (no test leakage).

    Args:
        dataset: Loaded `HARDataset`.

    Returns:
        Per-feature statistics merged with taxonomy metadata.
    """
    x_tr = dataset.X_train
    means = x_tr.mean(axis=0)
    stds = x_tr.std(axis=0)
    skews = x_tr.skew(axis=0)
    kurts = x_tr.kurtosis(axis=0)
    z_abs = np.abs((x_tr.to_numpy() - means.to_numpy()) / stds.to_numpy())
    outlier_rate = pd.Series(
        100.0 * (z_abs > 3.0).mean(axis=0), index=x_tr.columns
    )

    stats_df = pd.DataFrame(
        {
            "clean_name": x_tr.columns,
            "mean": means.to_numpy(),
            "std": stds.to_numpy(),
            "min": x_tr.min(axis=0).to_numpy(),
            "q25": x_tr.quantile(0.25, axis=0).to_numpy(),
            "median": x_tr.median(axis=0).to_numpy(),
            "q75": x_tr.quantile(0.75, axis=0).to_numpy(),
            "max": x_tr.max(axis=0).to_numpy(),
            "skewness": skews.to_numpy(),
            "kurtosis": kurts.to_numpy(),
            "pct_abs_z_gt_3": outlier_rate.to_numpy(),
        }
    )
    return dataset.feature_metadata.merge(
        stats_df, on="clean_name", how="inner"
    )


def compute_discriminative_features_train(
    dataset: HARDataset,
    top_k: int = 15,
) -> pd.DataFrame:
    """Rank training features by one-way ANOVA F-statistic across tasks.

    Evaluates four complementary classification sub-problems strictly on
    `X_train`:
      1. All 6 activities
      2. Dynamic vs. Static regimes
      3. SITTING vs. STANDING (key overlap hypothesis)
      4. Three walking activities (WALKING / UPSTAIRS / DOWNSTAIRS)

    Args:
        dataset: Loaded `HARDataset`.
        top_k: Number of top features to retain per task.

    Returns:
        Tidy DataFrame of top discriminative features and F-statistics.
    """
    x_tr = dataset.X_train.to_numpy()
    y_tr = dataset.y_train.to_numpy()
    feat_names = list(dataset.X_train.columns)

    is_dynamic = np.isin(y_tr, [1, 2, 3]).astype(int)
    sit_stand_mask = np.isin(y_tr, [4, 5])
    walk_mask = np.isin(y_tr, [1, 2, 3])

    tasks: List[Tuple[str, np.ndarray, np.ndarray]] = [
        ("All 6 Activities", x_tr, y_tr),
        ("Dynamic vs. Static", x_tr, is_dynamic),
        ("Sitting vs. Standing", x_tr[sit_stand_mask], y_tr[sit_stand_mask]),
        ("Walking Subclasses", x_tr[walk_mask], y_tr[walk_mask]),
    ]

    rows = []
    for task_name, x_sub, y_sub in tasks:
        f_vals, p_vals = f_classif(x_sub, y_sub)
        order = np.argsort(-f_vals)[:top_k]
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "task": task_name,
                    "rank": rank,
                    "feature": feat_names[int(idx)],
                    "f_statistic": round(float(f_vals[idx]), 2),
                    "p_value": float(p_vals[idx]),
                }
            )
    return pd.DataFrame(rows)


def compute_pca_and_centroids_train(
    dataset: HARDataset,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Fit PCA and compute class centroids strictly on training data.

    Args:
        dataset: Loaded `HARDataset`.

    Returns:
        Tuple of:
            - `pca_summary_df`: Components required for variance thresholds.
            - `pca_2d_df`: PC1/PC2 coordinates + activity labels (train).
            - `centroid_dist_df`: 6x6 Euclidean distance matrix of
              standardized activity centroids (train).
            - `cum_var_std`: Cumulative explained variance array (std).
    """
    x_tr = dataset.X_train.to_numpy()
    x_tr_std = StandardScaler().fit_transform(x_tr)

    pca_raw = PCA().fit(x_tr)
    pca_std = PCA().fit(x_tr_std)
    cum_raw = np.cumsum(pca_raw.explained_variance_ratio_)
    cum_std = np.cumsum(pca_std.explained_variance_ratio_)

    thresholds = [0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99]
    summary_rows = []
    for thr in thresholds:
        n_raw = int(np.searchsorted(cum_raw, thr) + 1)
        n_std = int(np.searchsorted(cum_std, thr) + 1)
        summary_rows.append(
            {
                "variance_threshold_pct": int(round(thr * 100)),
                "pcs_raw_scaled": n_raw,
                "pcs_standardized": n_std,
                "dim_reduction_std_pct": round(
                    100.0 * (1.0 - n_std / x_tr.shape[1]), 1
                ),
            }
        )
    pca_summary_df = pd.DataFrame(summary_rows)

    proj = pca_std.transform(x_tr_std)[:, :3]
    pca_2d_df = pd.DataFrame(
        {
            "PC1": proj[:, 0],
            "PC2": proj[:, 1],
            "PC3": proj[:, 2],
            "activity": dataset.y_train_labels.to_numpy(),
            "subject_id": dataset.subject_train.to_numpy(),
        }
    )
    pca_2d_df.attrs["var_ratio"] = pca_std.explained_variance_ratio_[:3]

    centroids = {}
    y_labels = dataset.y_train_labels.to_numpy()
    for act in ACTIVITY_ORDER:
        centroids[act] = x_tr_std[y_labels == act].mean(axis=0)

    dist_mat = np.zeros((len(ACTIVITY_ORDER), len(ACTIVITY_ORDER)))
    for i, act_i in enumerate(ACTIVITY_ORDER):
        for j, act_j in enumerate(ACTIVITY_ORDER):
            dist_mat[i, j] = float(
                np.linalg.norm(centroids[act_i] - centroids[act_j])
            )
    centroid_dist_df = pd.DataFrame(
        np.round(dist_mat, 2),
        index=ACTIVITY_ORDER,
        columns=ACTIVITY_ORDER,
    )
    return pca_summary_df, pca_2d_df, centroid_dist_df, cum_std


def plot_activity_and_subject_distribution(
    class_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: Activity balance (Train vs. Test) & Train Subject Coverage."""
    fig, axes = plt.subplots(
        1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )

    # Panel A: Grouped bar chart of Train vs Test percentages
    x_pos = np.arange(len(ACTIVITY_ORDER))
    width = 0.37
    short_names = [SHORT_LABELS[a] for a in ACTIVITY_ORDER]

    bars_tr = axes[0].bar(
        x_pos - width / 2,
        class_df["train_pct"],
        width=width,
        color="#0072B2",
        label="Train (n = 7,352; 21 subjects)",
        edgecolor="white",
    )
    bars_te = axes[0].bar(
        x_pos + width / 2,
        class_df["test_pct"],
        width=width,
        color="#E69F00",
        label="Test (n = 2,947; 9 unseen subjects)",
        edgecolor="white",
    )

    for bar in bars_tr:
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.35,
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#1b3b5c",
            fontweight="bold",
        )
    for bar in bars_te:
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.35,
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#8a5a00",
            fontweight="bold",
        )

    axes[0].axvline(2.5, color="#666666", linestyle="--", linewidth=1.1)
    axes[0].text(
        1.0, 21.8, "Dynamic Activities", ha="center",
        fontsize=9.5, fontweight="bold", color="#0072B2"
    )
    axes[0].text(
        4.0, 21.8, "Static Postures", ha="center",
        fontsize=9.5, fontweight="bold", color="#B24A00"
    )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_names, rotation=15, ha="right")
    axes[0].set_ylabel("Share of Split (%)")
    axes[0].set_ylim(0, 27.2)
    axes[0].set_title("A. Activity Class Balance (Train vs. Test)")
    axes[0].legend(
        loc="upper center", frameon=True, framealpha=0.95, fontsize=8.5
    )

    # Panel B: Stacked bar of windows per training subject
    train_subs = subject_df.loc[subject_df["split"] == "Train"].sort_values(
        "subject_id"
    )
    bottom = np.zeros(len(train_subs))
    sub_x = np.arange(len(train_subs))
    for act in ACTIVITY_ORDER:
        vals = train_subs[act].to_numpy()
        axes[1].bar(
            sub_x,
            vals,
            bottom=bottom,
            color=ACTIVITY_PALETTE[act],
            label=SHORT_LABELS[act],
            edgecolor="white",
            linewidth=0.4,
        )
        bottom += vals

    axes[1].set_xticks(sub_x)
    axes[1].set_xticklabels(
        [str(s) for s in train_subs["subject_id"]], fontsize=8.5
    )
    axes[1].set_xlabel("Training Participant ID (21 Volunteers)")
    axes[1].set_ylabel("Number of 2.56-sec Windows")
    axes[1].set_ylim(0, 470)
    axes[1].set_title(
        "B. Training Windows per Subject by Activity (All 6 Present)"
    )
    axes[1].legend(
        loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=8
    )

    fig.suptitle(
        "UCI HAR Dataset Split Integrity and Participant Activity Coverage",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_taxonomy_and_cleaning(
    feature_meta: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: Feature taxonomy breakdown & data cleaning audit summary."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Domain x Sensor counts
    ct = pd.crosstab(feature_meta["domain"], feature_meta["sensor"]).reindex(
        ["Time", "Frequency", "Angle"]
    )
    ct.plot(
        kind="bar",
        stacked=True,
        ax=axes[0],
        color=["#0072B2", "#E69F00", "#009E73"],
        edgecolor="white",
    )
    axes[0].set_title("A. 561 Raw Features by Domain & Sensor")
    axes[0].set_xlabel("Signal Domain")
    axes[0].set_ylabel("Feature Count")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(
        title="Sensor", loc="upper right", frameon=True, fontsize=8.5
    )
    for idx, total in enumerate(ct.sum(axis=1)):
        axes[0].text(
            idx, total + 5, str(int(total)),
            ha="center", va="bottom", fontweight="bold", fontsize=9.5
        )
    axes[0].set_ylim(0, 330)

    # Panel B: Top statistic families
    stat_counts = feature_meta["statistic"].value_counts().head(10)[::-1]
    axes[1].barh(
        stat_counts.index,
        stat_counts.values,
        color="#4C78A8",
        edgecolor="white",
    )
    for i, v in enumerate(stat_counts.values):
        axes[1].text(v + 1.5, i, str(int(v)), va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(stat_counts.values) + 22)
    axes[1].set_xlabel("Feature Count")
    axes[1].set_title("B. Top 10 Extracted Statistic Families")

    # Panel C: Data cleaning issues identified & resolved
    cleaning_items = [
        ("Duplicate Name\nColumns Fixed\n(bandsEnergy X/Y/Z)", 126, "#D55E00"),
        ("BodyBody Typo\nNormalized\n(fBodyBody -> fBody)", 39, "#E69F00"),
        (
            "Exact Duplicate\nColumns Removed\n(tGravityAccMag & sma)",
            21,
            "#CC79A7",
        ),
        ("Missing / Inf /\nDuplicate Rows\n(Zero Defects)", 0, "#009E73"),
    ]
    labels = [x[0] for x in cleaning_items]
    counts = [x[1] for x in cleaning_items]
    colors = [x[2] for x in cleaning_items]

    y_pos = np.arange(len(labels))
    axes[2].barh(y_pos, counts, color=colors, edgecolor="white")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(labels, fontsize=8.8)
    axes[2].invert_yaxis()
    for i, val in enumerate(counts):
        axes[2].text(
            val + 2, i, f"{val} cols" if i < 3 else "0 defects",
            va="center", fontweight="bold", fontsize=9
        )
    axes[2].set_xlim(0, 158)
    axes[2].set_xlabel("Affected Columns / Records")
    axes[2].set_title("C. Data Cleaning & Quality Audit")

    fig.suptitle(
        "Feature Space Composition and Data Cleaning Discoveries "
        "(561 Raw Features)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_variance_and_skewness(
    feat_stats: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Spread of feature std and skewness on X_train."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    sns.histplot(
        feat_stats["std"],
        bins=35,
        kde=True,
        color="#0072B2",
        ax=axes[0],
        edgecolor="white",
    )
    med_std = feat_stats["std"].median()
    min_std = feat_stats["std"].min()
    max_std = feat_stats["std"].max()
    axes[0].axvline(
        med_std, color="#D55E00", linestyle="--", linewidth=1.6,
        label=f"Median = {med_std:.3f}"
    )
    axes[0].set_title(
        f"A. Feature Standard Deviations on Train "
        f"({max_std / min_std:.1f}x Spread)"
    )
    axes[0].set_xlabel("Standard Deviation (Features Bounded in [-1, 1])")
    axes[0].set_ylabel("Number of Features")
    axes[0].legend(frameon=True)
    axes[0].annotate(
        f"Min: {min_std:.3f}\nMax: {max_std:.3f}\n"
        "Motivates fold-fitted\nStandardScaler for LR & PCA",
        xy=(0.56, 0.65),
        xycoords="axes fraction",
        bbox={"boxstyle": "round,pad=0.4", "fc": "#f8f9fa", "ec": "#bbbbbb"},
        fontsize=8.8,
    )

    skew_clipped = feat_stats["skewness"].clip(-4, 6)
    sns.histplot(
        skew_clipped,
        bins=35,
        kde=True,
        color="#009E73",
        ax=axes[1],
        edgecolor="white",
    )
    axes[1].axvline(-1.0, color="#D55E00", linestyle="--", linewidth=1.2)
    axes[1].axvline(
        1.0, color="#D55E00", linestyle="--", linewidth=1.2,
        label="|Skewness| = 1.0 threshold"
    )
    n_skew1 = int((feat_stats["skewness"].abs() > 1.0).sum())
    n_skew2 = int((feat_stats["skewness"].abs() > 2.0).sum())
    axes[1].set_title(
        "B. Feature Skewness Distribution on Train (Clipped at [-4, 6])"
    )
    axes[1].set_xlabel("Sample Skewness")
    axes[1].set_ylabel("Number of Features")
    axes[1].legend(loc="upper right", frameon=True)
    n_feat = len(feat_stats)
    axes[1].annotate(
        f"|Skew| > 1: {n_skew1} / {n_feat} ({100 * n_skew1 / n_feat:.1f}%)\n"
        f"|Skew| > 2: {n_skew2} / {n_feat} ({100 * n_skew2 / n_feat:.1f}%)\n"
        f"Max skew: {feat_stats['skewness'].max():.2f}",
        xy=(0.56, 0.56),
        xycoords="axes fraction",
        bbox={"boxstyle": "round,pad=0.4", "fc": "#f8f9fa", "ec": "#bbbbbb"},
        fontsize=8.8,
    )

    fig.suptitle(
        "Training Feature Scale Heterogeneity and Distributional Asymmetry",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_structure(
    dataset: HARDataset,
    out_path: Path,
) -> pd.DataFrame:
    """Figure 4: Pairwise multicollinearity histogram & core signal heatmap."""
    corr_mat = dataset.X_train.corr().to_numpy()
    abs_corr = np.abs(corr_mat)
    iu = np.triu_indices_from(abs_corr, k=1)
    pair_corrs = abs_corr[iu]
    n_feat = abs_corr.shape[0]

    np.fill_diagonal(abs_corr, 0.0)
    summary_rows = []
    for thr in (0.80, 0.90, 0.95, 0.99, 0.9999):
        n_pairs = int((pair_corrs >= thr).sum())
        n_feats = int((abs_corr >= thr).any(axis=1).sum())
        summary_rows.append(
            {
                "abs_r_threshold": thr,
                "num_pairs": n_pairs,
                "pct_of_all_pairs": round(
                    100.0 * n_pairs / len(pair_corrs), 2
                ),
                "num_features_involved": n_feats,
                "pct_of_features": round(100.0 * n_feats / n_feat, 1),
            }
        )
    corr_summary_df = pd.DataFrame(summary_rows)

    fig, axes = plt.subplots(
        1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # Panel A: Distribution of |r| across all feature pairs
    sns.histplot(
        pair_corrs, bins=40, color="#4C78A8", edgecolor="white", ax=axes[0]
    )
    for thr, col in ((0.80, "#E69F00"), (0.90, "#D55E00"), (0.95, "#A50026")):
        n_f = int((abs_corr >= thr).any(axis=1).sum())
        axes[0].axvline(
            thr, color=col, linestyle="--", linewidth=1.6,
            label=(
                f"|r| >= {thr:.2f}: {n_f}/{n_feat} feats "
                f"({100 * n_f / n_feat:.1f}%)"
            ),
        )
    axes[0].set_title(
        f"A. Distribution of |r| Across All {len(pair_corrs):,} "
        "Feature Pairs (Train)"
    )
    axes[0].set_xlabel("Absolute Pearson Correlation |r|")
    axes[0].set_ylabel("Number of Feature Pairs")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel B: Heatmap of 24 core signal mean/std features
    core_features = [
        "tBodyAcc-mean()-X",
        "tBodyAcc-std()-X",
        "tBodyAcc-std()-Y",
        "tBodyAcc-std()-Z",
        "tGravityAcc-mean()-X",
        "tGravityAcc-mean()-Y",
        "tGravityAcc-mean()-Z",
        "tBodyAccJerk-std()-X",
        "tBodyAccJerk-std()-Y",
        "tBodyGyro-std()-X",
        "tBodyGyro-std()-Y",
        "tBodyGyro-std()-Z",
        "tBodyGyroJerk-std()-X",
        "tBodyAccMag-mean()",
        "tBodyAccMag-std()",
        "tBodyGyroJerkMag-std()",
        "tBodyAccJerkMag-std()",
        "tBodyGyroMag-std()",
        "fBodyAcc-mean()-X",
        "fBodyAcc-std()-X",
        "fBodyAccJerk-entropy()-X",
        "fBodyAccMag-std()",
        "angle(X,gravityMean)",
        "angle(Y,gravityMean)",
    ]
    sub_corr = dataset.X_train[core_features].corr()
    sns.heatmap(
        sub_corr,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.78, "label": "Pearson r"},
        xticklabels=True,
        yticklabels=True,
        ax=axes[1],
    )
    axes[1].set_title(
        "B. Correlation Structure Among 24 Representative Signals"
    )
    axes[1].tick_params(axis="x", labelsize=7.5, rotation=90)
    axes[1].tick_params(axis="y", labelsize=7.5)

    fig.suptitle(
        "Severe Multicollinearity in UCI HAR Features (Training Set)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return corr_summary_df


def plot_discriminative_features(
    dataset: HARDataset,
    disc_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 5: Top ANOVA discriminators & class-conditional boxplots."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))

    # Top-left: Top 10 overall 6-class ANOVA F-stats
    top_all = disc_df.loc[disc_df["task"] == "All 6 Activities"].head(10)[::-1]
    axes[0, 0].barh(
        top_all["feature"],
        top_all["f_statistic"],
        color="#0072B2",
        edgecolor="white",
    )
    for i, val in enumerate(top_all["f_statistic"]):
        axes[0, 0].text(val + 400, i, f"{val:,.0f}", va="center", fontsize=8)
    axes[0, 0].set_xlim(0, top_all["f_statistic"].max() * 1.18)
    axes[0, 0].set_xlabel("One-Way ANOVA F-Statistic (Train)")
    axes[0, 0].set_title("A. Top 10 Overall 6-Class Discriminative Features")

    # Top-right: Top 10 Sitting vs Standing ANOVA F-stats
    top_ss = disc_df.loc[disc_df["task"] == "Sitting vs. Standing"].head(10)[
        ::-1
    ]
    axes[0, 1].barh(
        top_ss["feature"],
        top_ss["f_statistic"],
        color="#D55E00",
        edgecolor="white",
    )
    for i, val in enumerate(top_ss["f_statistic"]):
        axes[0, 1].text(val + 40, i, f"{val:,.0f}", va="center", fontsize=8)
    axes[0, 1].set_xlim(0, top_ss["f_statistic"].max() * 1.18)
    axes[0, 1].set_xlabel("One-Way ANOVA F-Statistic (Train)")
    axes[0, 1].set_title("B. Top 10 Sitting vs. Standing Discriminators")

    # Bottom-left & Bottom-right: Boxplots of 2 anchor physical features
    plot_df = pd.DataFrame(
        {
            "activity": dataset.y_train_labels,
            "fBodyAccJerk-entropy()-X": dataset.X_train[
                "fBodyAccJerk-entropy()-X"
            ],
            "tGravityAcc-mean()-X": dataset.X_train["tGravityAcc-mean()-X"],
        }
    )
    short_order = [SHORT_LABELS[a] for a in ACTIVITY_ORDER]
    plot_df["short_activity"] = plot_df["activity"].map(SHORT_LABELS)
    short_palette = {SHORT_LABELS[k]: v for k, v in ACTIVITY_PALETTE.items()}

    sns.boxplot(
        data=plot_df,
        x="short_activity",
        y="fBodyAccJerk-entropy()-X",
        hue="short_activity",
        order=short_order,
        palette=short_palette,
        legend=False,
        fliersize=1.8,
        ax=axes[1, 0],
    )
    axes[1, 0].axvline(2.5, color="#555555", linestyle="--", linewidth=1.1)
    axes[1, 0].set_xlabel("Activity")
    axes[1, 0].set_ylabel("Normalized Feature Value")
    axes[1, 0].set_title(
        "C. Dynamic vs. Static Separation: fBodyAccJerk-entropy()-X"
    )

    sns.boxplot(
        data=plot_df,
        x="short_activity",
        y="tGravityAcc-mean()-X",
        hue="short_activity",
        order=short_order,
        palette=short_palette,
        legend=False,
        fliersize=1.8,
        ax=axes[1, 1],
    )
    axes[1, 1].axvline(2.5, color="#555555", linestyle="--", linewidth=1.1)
    axes[1, 1].set_xlabel("Activity")
    axes[1, 1].set_ylabel("Normalized Feature Value")
    axes[1, 1].set_title(
        "D. Posture Orientation (Laying Separation): tGravityAcc-mean()-X"
    )

    fig.suptitle(
        "Feature Discriminative Power Across Activity Regimes (Training Set)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sitting_vs_standing_deep_dive(
    dataset: HARDataset,
    out_path: Path,
) -> None:
    """Figure 6: Sitting vs. Standing overlap & subject-level shift."""
    mask = dataset.y_train_labels.isin(["SITTING", "STANDING"])
    sub_df = pd.DataFrame(
        {
            "subject_id": dataset.subject_train[mask],
            "activity": dataset.y_train_labels[mask],
            "tGravityAcc-mean()-Y": dataset.X_train.loc[
                mask, "tGravityAcc-mean()-Y"
            ],
            "fBodyGyro-meanFreq()-X": dataset.X_train.loc[
                mask, "fBodyGyro-meanFreq()-X"
            ],
        }
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.0, 1.3]}
    )

    # Panel A: 2D overlap scatter of top 2 orthogonal discriminators
    for act, color in (("SITTING", "#E69F00"), ("STANDING", "#D55E00")):
        grp = sub_df.loc[sub_df["activity"] == act]
        axes[0].scatter(
            grp["tGravityAcc-mean()-Y"],
            grp["fBodyGyro-meanFreq()-X"],
            alpha=0.35,
            s=14,
            color=color,
            label=f"{SHORT_LABELS[act]} (n = {len(grp)})",
            edgecolors="none",
        )
    axes[0].set_xlabel("tGravityAcc-mean()-Y (Pelvic Tilt Axis)")
    axes[0].set_ylabel("fBodyGyro-meanFreq()-X (Gyro Mean Frequency)")
    axes[0].set_title("A. Window-Level Overlap: Sitting vs. Standing (Train)")
    axes[0].legend(frameon=True, markerscale=1.8)

    # Panel B: Per-subject dumbbell plot showing waist-orientation shift
    piv = (
        sub_df.groupby(["subject_id", "activity"])["tGravityAcc-mean()-Y"]
        .mean()
        .unstack()
        .sort_values("STANDING")
    )
    y_pos = np.arange(len(piv))
    for idx, (_, row) in enumerate(piv.iterrows()):
        axes[1].plot(
            [row["STANDING"], row["SITTING"]],
            [idx, idx],
            color="#888888",
            linewidth=1.5,
            zorder=1,
        )
    axes[1].scatter(
        piv["STANDING"],
        y_pos,
        color="#D55E00",
        s=55,
        zorder=3,
        label="Subject Mean: Standing",
    )
    axes[1].scatter(
        piv["SITTING"],
        y_pos,
        color="#E69F00",
        s=55,
        zorder=3,
        label="Subject Mean: Sitting",
        edgecolors="#5a3b00",
        linewidths=0.6,
    )
    # Global midpoint threshold reference
    global_mid = 0.5 * (piv["STANDING"].mean() + piv["SITTING"].mean())
    axes[1].axvline(
        global_mid,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label=f"Global midpoint ({global_mid:.2f})",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"Subj {s}" for s in piv.index], fontsize=8.5)
    axes[1].set_xlabel("Subject Mean tGravityAcc-mean()-Y")
    axes[1].set_title(
        "B. Between-Subject Shift Explains Unseen-User Confusion "
        "(20/21 Same Direction)"
    )
    axes[1].legend(
        loc="upper left", frameon=True, framealpha=0.95, fontsize=8.5
    )

    fig.suptitle(
        "Core Modeling Challenge: Why Sitting and Standing Overlap "
        "Across Subjects",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pca_variance_and_projection(
    pca_summary_df: pd.DataFrame,
    pca_2d_df: pd.DataFrame,
    cum_var_std: np.ndarray,
    out_path: Path,
) -> None:
    """Figure 7: Standardized PCA cumulative variance & 2D class projection."""
    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]}
    )

    # Panel A: Cumulative variance curve
    n_show = 220
    pcs = np.arange(1, n_show + 1)
    axes[0].plot(
        pcs, 100.0 * cum_var_std[:n_show], color="#0072B2", linewidth=2.2
    )
    marker_thresholds = [80, 90, 95, 99]
    marker_colors = ["#009E73", "#E69F00", "#D55E00", "#CC79A7"]
    for thr, col in zip(marker_thresholds, marker_colors):
        row = pca_summary_df.loc[
            pca_summary_df["variance_threshold_pct"] == thr
        ].iloc[0]
        n_pc = int(row["pcs_standardized"])
        axes[0].scatter([n_pc], [thr], color=col, s=55, zorder=4)
        axes[0].hlines(thr, 1, n_pc, colors=col, linestyles=":", linewidth=1.1)
        axes[0].vlines(n_pc, 0, thr, colors=col, linestyles=":", linewidth=1.1)
        axes[0].annotate(
            f"{thr}% ({n_pc} PCs)",
            xy=(n_pc, thr),
            xytext=(n_pc + 10, thr - 6.5 if thr > 85 else thr - 8.5),
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )
    axes[0].set_xlim(0, 242)
    axes[0].set_ylim(45, 103)
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Explained Variance (%)")
    axes[0].set_title(
        "A. PCA Variance Explained (Standardized Train Features)"
    )

    # Panel B: 2D PCA projection (PC1 vs PC2)
    var_ratio = pca_2d_df.attrs["var_ratio"]
    for act in ACTIVITY_ORDER:
        sub = pca_2d_df.loc[pca_2d_df["activity"] == act]
        axes[1].scatter(
            sub["PC1"],
            sub["PC2"],
            s=10,
            alpha=0.45,
            color=ACTIVITY_PALETTE[act],
            label=SHORT_LABELS[act],
            edgecolors="none",
        )
    axes[1].set_xlim(-22, 82)
    axes[1].set_ylim(-25, 45)
    axes[1].set_xlabel(f"PC1 ({100.0 * var_ratio[0]:.1f}% Variance)")
    axes[1].set_ylabel(f"PC2 ({100.0 * var_ratio[1]:.1f}% Variance)")
    axes[1].set_title(
        "B. 2D PCA Projection: Dynamic vs. Static Separation Along PC1"
    )
    axes[1].legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        markerscale=2.2,
    )

    fig.suptitle(
        "Intrinsic Dimensionality and Unsupervised Cluster Structure "
        "(Train Only)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_centroid_distance_matrix(
    centroid_dist_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 8: Pairwise Euclidean distance heatmap of class centroids."""
    short_names = [SHORT_LABELS[a] for a in centroid_dist_df.index]
    display_df = centroid_dist_df.copy()
    display_df.index = short_names
    display_df.columns = short_names

    dyn = [a for a in ACTIVITY_ORDER if a in DYNAMIC_ACTIVITIES]
    sta = [a for a in ACTIVITY_ORDER if a not in DYNAMIC_ACTIVITIES]
    cross = centroid_dist_df.loc[dyn, sta].to_numpy()
    sit_stand = centroid_dist_df.loc["SITTING", "STANDING"]

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(
        display_df,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        square=True,
        linewidths=0.6,
        cbar_kws={"label": "Euclidean Distance (Standardized Features)"},
        ax=ax,
    )
    ax.axhline(3, color="#D55E00", linewidth=2.0)
    ax.axvline(3, color="#D55E00", linewidth=2.0)
    ax.set_title(
        "Pairwise Activity Centroid Distances (Standardized Train Set)\n"
        f"Closest Pair: Sitting vs. Standing ({sit_stand:.2f}); "
        f"Dynamic vs. Static: {cross.min():.1f}–{cross.max():.1f}",
        fontsize=11.5,
        pad=12,
    )
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_full_eda(
    data_dir: Path = DEFAULT_DATA_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    tables_dir: Path = DEFAULT_TABLES_DIR,
) -> Dict[str, pd.DataFrame]:
    """Execute complete EDA workflow and save all figures and tables.

    Args:
        data_dir: Path to raw UCI HAR `Data/` directory.
        figures_dir: Destination folder for 300-DPI PNG figures.
        tables_dir: Destination folder for CSV summary tables.

    Returns:
        Dictionary of key EDA summary DataFrames for interactive reuse.
    """
    configure_plot_style()
    fig_path = Path(figures_dir)
    tab_path = Path(tables_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    tab_path.mkdir(parents=True, exist_ok=True)

    dataset = load_har_dataset(data_dir=data_dir)
    export_prepared_artifacts(dataset, tables_dir=tab_path)

    class_df = compute_class_distribution(dataset)
    subject_df = compute_subject_summary(dataset)
    feat_stats_df = compute_feature_stats_train(dataset)
    disc_df = compute_discriminative_features_train(dataset, top_k=15)
    pca_summary_df, pca_2d_df, centroid_dist_df, cum_var_std = (
        compute_pca_and_centroids_train(dataset)
    )

    plot_activity_and_subject_distribution(
        class_df, subject_df, fig_path / "01_activity_distribution.png"
    )
    plot_feature_taxonomy_and_cleaning(
        dataset.feature_metadata,
        fig_path / "02_feature_taxonomy_and_cleaning.png",
    )
    plot_feature_variance_and_skewness(
        feat_stats_df, fig_path / "03_feature_variance_and_skewness.png"
    )
    corr_summary_df = plot_correlation_structure(
        dataset, fig_path / "04_correlation_structure.png"
    )
    plot_discriminative_features(
        dataset, disc_df, fig_path / "05_discriminative_features.png"
    )
    plot_sitting_vs_standing_deep_dive(
        dataset, fig_path / "06_sitting_vs_standing_deep_dive.png"
    )
    plot_pca_variance_and_projection(
        pca_summary_df,
        pca_2d_df,
        cum_var_std,
        fig_path / "07_pca_variance_and_projection.png",
    )
    plot_centroid_distance_matrix(
        centroid_dist_df, fig_path / "08_class_centroid_distances.png"
    )

    class_df.to_csv(tab_path / "class_distribution.csv", index=False)
    subject_df.to_csv(tab_path / "subject_summary.csv", index=False)
    feat_stats_df.to_csv(
        tab_path / "feature_statistics_train.csv", index=False
    )
    corr_summary_df.to_csv(
        tab_path / "multicollinearity_summary.csv", index=False
    )
    disc_df.to_csv(tab_path / "top_discriminative_features.csv", index=False)
    pca_summary_df.to_csv(tab_path / "pca_variance_summary.csv", index=False)
    centroid_dist_df.to_csv(tab_path / "centroid_distances.csv")

    return {
        "class_distribution": class_df,
        "subject_summary": subject_df,
        "feature_statistics": feat_stats_df,
        "multicollinearity": corr_summary_df,
        "discriminative_features": disc_df,
        "pca_summary": pca_summary_df,
        "centroid_distances": centroid_dist_df,
    }


def main() -> None:
    """CLI entry point for generating all EDA figures and summary tables."""
    results = run_full_eda()
    print("=== EDA Summary Tables Generated ===")
    for name, df in results.items():
        print(f"  - {name:24s}: shape={df.shape}")
    print(f"\nFigures saved to: {DEFAULT_FIGURES_DIR}")
    print(f"Tables  saved to: {DEFAULT_TABLES_DIR}")


if __name__ == "__main__":
    main()
