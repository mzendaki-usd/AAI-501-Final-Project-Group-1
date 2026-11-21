"""Data loading, cleaning, validation, and CV splitting for UCI HAR.

This module implements Step 1 of the AAI-501 Group 1 workflow:
1. Loads the raw UCI Human Activity Recognition (HAR) dataset from `Data/`.
2. Resolves all 84 duplicate feature-name collisions (`bandsEnergy()` across
   X, Y, and Z axes) and normalizes the 39 `BodyBody` naming typos.
3. Audits dataset integrity (shapes, missing/infinite values, bounds,
   duplicate rows, constant features, and strict train/test subject
   disjointness).
4. Detects exact bit-for-bit duplicate feature columns using ONLY the
   training set to prevent any test-set leakage.
5. Provides a shared participant-grouped cross-validation splitter so all
   downstream classifiers and unsupervised analyses evaluate on identical
   unseen-subject folds.

Usage:
    python -m src.data_prep
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "Data"
DEFAULT_PROCESSED_DIR = DEFAULT_DATA_DIR / "processed"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

ACTIVITY_ORDER: List[str] = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

DYNAMIC_ACTIVITIES = frozenset(
    {"WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"}
)
STATIC_ACTIVITIES = frozenset({"SITTING", "STANDING", "LAYING"})


@dataclass(frozen=True)
class HARDataset:
    """Container for cleaned UCI HAR train/test splits and metadata.

    Attributes:
        X_train: Cleaned training feature matrix (7,352 x n_features).
        y_train: Integer activity labels for training (1..6).
        y_train_labels: Human-readable activity names for training.
        subject_train: Participant IDs for training (21 unique subjects).
        X_test: Cleaned test feature matrix (2,947 x n_features).
        y_test: Integer activity labels for testing (1..6).
        y_test_labels: Human-readable activity names for testing.
        subject_test: Participant IDs for testing (9 unique subjects).
        activity_map: Mapping from integer label (1..6) to activity name.
        feature_metadata: Feature-level taxonomy and cleaning provenance.
        exact_duplicate_columns: Exact duplicate feature names identified
            solely on the training split.
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    y_train_labels: pd.Series
    subject_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    y_test_labels: pd.Series
    subject_test: pd.Series
    activity_map: Dict[int, str]
    feature_metadata: pd.DataFrame
    exact_duplicate_columns: List[str]


def load_activity_labels(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[int, str]:
    """Load the mapping from integer activity codes (1..6) to names.

    Args:
        data_dir: Path to the raw UCI HAR `Data/` directory.

    Returns:
        Dictionary mapping integer label IDs to activity strings.
    """
    path = Path(data_dir) / "activity_labels.txt"
    activity_map: Dict[int, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                code_str, label = stripped.split(maxsplit=1)
                activity_map[int(code_str)] = label
    return activity_map


def load_raw_feature_names(data_dir: Path = DEFAULT_DATA_DIR) -> List[str]:
    """Load the 561 raw feature names from `features.txt`.

    Args:
        data_dir: Path to the raw UCI HAR `Data/` directory.

    Returns:
        Ordered list of 561 raw feature strings.
    """
    path = Path(data_dir) / "features.txt"
    features: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                _, name = stripped.split(maxsplit=1)
                features.append(name)
    return features


def clean_feature_names(
    raw_names: List[str],
) -> Tuple[List[str], List[Dict[str, object]]]:
    """Disambiguate duplicate UCI HAR feature names and fix naming typos.

    In `features.txt`, 42 `bandsEnergy()` features across `fBodyAcc`,
    `fBodyAccJerk`, and `fBodyGyro` appear three times without axis
    suffixes (84 name collisions across 126 columns). Correlation against
    the respective `energy()-X/Y/Z` signals confirms the three contiguous
    14-bin blocks correspond to axes X, Y, and Z in order. Additionally,
    39 magnitude features contain the repeated prefix typo `BodyBody`.

    Args:
        raw_names: Raw feature names in original column order.

    Returns:
        Tuple of:
            - List of 561 unique cleaned feature names.
            - List of per-feature metadata dictionaries recording raw
              name, cleaned name, applied cleaning actions, and taxonomy.
    """
    axes = ("X", "Y", "Z")
    bands_seen: Dict[str, int] = {}
    cleaned_names: List[str] = []
    metadata_rows: List[Dict[str, object]] = []

    for idx, raw_name in enumerate(raw_names, start=1):
        name = raw_name
        was_duplicate_name = False
        had_bodybody_typo = False

        if "bandsEnergy()" in name:
            occurrence = bands_seen.get(name, 0)
            if occurrence >= len(axes):
                raise ValueError(
                    f"Unexpected bandsEnergy occurrence {occurrence} "
                    f"for feature '{name}'."
                )
            bands_seen[name] = occurrence + 1
            name = f"{name}-{axes[occurrence]}"
            was_duplicate_name = True

        if "BodyBody" in name:
            name = name.replace("BodyBody", "Body")
            had_bodybody_typo = True

        taxonomy = _parse_feature_taxonomy(name)
        cleaned_names.append(name)
        metadata_rows.append(
            {
                "raw_index": idx,
                "raw_name": raw_name,
                "clean_name": name,
                "was_duplicate_name": was_duplicate_name,
                "had_bodybody_typo": had_bodybody_typo,
                **taxonomy,
            }
        )

    if len(set(cleaned_names)) != len(cleaned_names):
        raise ValueError("Cleaned feature names are not unique.")

    return cleaned_names, metadata_rows


def _parse_feature_taxonomy(clean_name: str) -> Dict[str, str]:
    """Parse domain, sensor, signal group, statistic, and axis metadata.

    Args:
        clean_name: Cleaned UCI HAR feature name.

    Returns:
        Dictionary with keys `domain`, `sensor`, `signal_group`,
        `statistic`, and `axis`.
    """
    if clean_name.startswith("angle("):
        if "Acc" in clean_name:
            sensor = "Accelerometer"
        elif "Gyro" in clean_name:
            sensor = "Gyroscope"
        else:
            sensor = "Gravity/Orientation"
        axis_match = re.match(r"angle\(([XYZ]),", clean_name)
        axis = axis_match.group(1) if axis_match else "Vector"
        return {
            "domain": "Angle",
            "sensor": sensor,
            "signal_group": "angle",
            "statistic": "angle",
            "axis": axis,
        }

    domain = "Time" if clean_name.startswith("t") else "Frequency"
    parts = clean_name.split("-")
    signal_group = parts[0]

    if "Acc" in signal_group:
        sensor = "Accelerometer"
    elif "Gyro" in signal_group:
        sensor = "Gyroscope"
    else:
        sensor = "Other"

    raw_stat = parts[1] if len(parts) > 1 else "unknown"
    statistic = re.sub(r"\(\).*$", "", raw_stat)

    if signal_group.endswith("Mag"):
        axis = "Mag"
    elif len(parts) >= 3:
        tail = parts[-1]
        if tail in {"X", "Y", "Z"}:
            axis = tail
        elif re.match(r"^[XYZ],\d+$", tail):
            axis = tail.split(",")[0]
        elif re.match(r"^[XYZ],[XYZ]$", tail):
            axis = tail.replace(",", "")
        else:
            axis = "XYZ"
    else:
        axis = "XYZ"

    return {
        "domain": domain,
        "sensor": sensor,
        "signal_group": signal_group,
        "statistic": statistic,
        "axis": axis,
    }


def detect_exact_duplicate_columns(
    X_train: pd.DataFrame,
) -> pd.DataFrame:
    """Identify exact bit-for-bit duplicate feature columns on X_train.

    Operates strictly on the training matrix to avoid test-set leakage.
    Two columns are flagged as exact duplicates when every training value
    matches identically (`np.array_equal`).

    Args:
        X_train: Training feature DataFrame.

    Returns:
        DataFrame with columns `duplicate_column` and `identical_to`.
    """
    values = X_train.to_numpy()
    columns = list(X_train.columns)
    kept_indices: List[int] = []
    duplicate_records: List[Dict[str, str]] = []

    for col_idx in range(values.shape[1]):
        matched_idx: Optional[int] = None
        for ref_idx in kept_indices:
            if np.array_equal(values[:, col_idx], values[:, ref_idx]):
                matched_idx = ref_idx
                break
        if matched_idx is not None:
            duplicate_records.append(
                {
                    "duplicate_column": columns[col_idx],
                    "identical_to": columns[matched_idx],
                }
            )
        else:
            kept_indices.append(col_idx)

    return pd.DataFrame(
        duplicate_records,
        columns=["duplicate_column", "identical_to"],
    )


def _load_split_files(
    split_dir: Path,
    split_name: str,
    feature_names: List[str],
    activity_map: Dict[int, str],
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load X, y, and subject files for a single split (`train` or `test`).

    Args:
        split_dir: Directory containing `X_<split>.txt`, `y_<split>.txt`,
            and `subject_<split>.txt`.
        split_name: Either `'train'` or `'test'`.
        feature_names: Cleaned unique column names.
        activity_map: Mapping from integer label IDs to activity names.

    Returns:
        Tuple `(X_df, y_series, y_label_series, subject_series)`.
    """
    x_values = np.loadtxt(split_dir / f"X_{split_name}.txt", dtype=np.float64)
    y_values = np.loadtxt(split_dir / f"y_{split_name}.txt", dtype=np.int64)
    s_values = np.loadtxt(
        split_dir / f"subject_{split_name}.txt", dtype=np.int64
    )

    x_df = pd.DataFrame(x_values, columns=feature_names)
    y_series = pd.Series(y_values, name="activity_id")
    y_labels = y_series.map(activity_map).rename("activity")
    subject_series = pd.Series(s_values, name="subject_id")
    return x_df, y_series, y_labels, subject_series


def load_har_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    drop_exact_duplicates: bool = False,
) -> HARDataset:
    """Load, clean, and validate the UCI HAR dataset.

    Args:
        data_dir: Path to raw `Data/` directory.
        drop_exact_duplicates: If True, removes the 21 exact bit-for-bit
            duplicate columns identified on `X_train` (yielding 540
            unique features). Defaults to False to preserve all 561
            cleaned features for proposal baseline parity.

    Returns:
        Validated `HARDataset` instance.
    """
    data_path = Path(data_dir)
    activity_map = load_activity_labels(data_path)
    raw_names = load_raw_feature_names(data_path)
    clean_names, meta_rows = clean_feature_names(raw_names)

    X_train, y_train, y_train_labels, subject_train = _load_split_files(
        data_path / "train", "train", clean_names, activity_map
    )
    X_test, y_test, y_test_labels, subject_test = _load_split_files(
        data_path / "test", "test", clean_names, activity_map
    )

    dup_df = detect_exact_duplicate_columns(X_train)
    dup_lookup = dict(
        zip(dup_df["duplicate_column"], dup_df["identical_to"])
    )
    exact_dup_cols = list(dup_df["duplicate_column"])

    feature_metadata = pd.DataFrame(meta_rows)
    feature_metadata["is_exact_duplicate"] = feature_metadata[
        "clean_name"
    ].isin(dup_lookup)
    feature_metadata["duplicate_of"] = (
        feature_metadata["clean_name"].map(dup_lookup).fillna("")
    )

    if drop_exact_duplicates and exact_dup_cols:
        X_train = X_train.drop(columns=exact_dup_cols)
        X_test = X_test.drop(columns=exact_dup_cols)

    dataset = HARDataset(
        X_train=X_train,
        y_train=y_train,
        y_train_labels=y_train_labels,
        subject_train=subject_train,
        X_test=X_test,
        y_test=y_test,
        y_test_labels=y_test_labels,
        subject_test=subject_test,
        activity_map=activity_map,
        feature_metadata=feature_metadata,
        exact_duplicate_columns=exact_dup_cols,
    )
    validate_dataset(dataset, expect_deduplicated=drop_exact_duplicates)
    return dataset


def validate_dataset(
    dataset: HARDataset,
    expect_deduplicated: bool = False,
) -> pd.DataFrame:
    """Run structural, value-range, and leakage-safety checks on HAR splits.

    Args:
        dataset: Loaded `HARDataset` to verify.
        expect_deduplicated: Whether exact duplicate columns were dropped.

    Returns:
        Summary audit DataFrame detailing all verification checks.

    Raises:
        ValueError: If any hard integrity invariant fails.
    """
    expected_cols = 540 if expect_deduplicated else 561
    train_subjects = set(dataset.subject_train.unique())
    test_subjects = set(dataset.subject_test.unique())
    overlap_subjects = train_subjects.intersection(test_subjects)

    train_vals = dataset.X_train.to_numpy()
    test_vals = dataset.X_test.to_numpy()

    train_nans = int(np.isnan(train_vals).sum())
    test_nans = int(np.isnan(test_vals).sum())
    train_infs = int(np.isinf(train_vals).sum())
    test_infs = int(np.isinf(test_vals).sum())

    train_dup_rows = int(dataset.X_train.duplicated().sum())
    test_dup_rows = int(dataset.X_test.duplicated().sum())
    cross_dup_rows = int(
        pd.concat(
            [dataset.X_train, dataset.X_test], ignore_index=True
        ).duplicated().sum()
    )

    train_zero_var = int((dataset.X_train.std(axis=0) == 0).sum())
    unique_col_names = len(set(dataset.X_train.columns))

    checks = [
        (
            "Train shape",
            f"{dataset.X_train.shape[0]} x {dataset.X_train.shape[1]}",
            dataset.X_train.shape == (7352, expected_cols),
        ),
        (
            "Test shape",
            f"{dataset.X_test.shape[0]} x {dataset.X_test.shape[1]}",
            dataset.X_test.shape == (2947, expected_cols),
        ),
        (
            "Target alignment (train/test)",
            f"{len(dataset.y_train)} / {len(dataset.y_test)}",
            len(dataset.y_train) == len(dataset.X_train)
            and len(dataset.y_test) == len(dataset.X_test),
        ),
        (
            "Unique cleaned feature names",
            f"{unique_col_names} / {dataset.X_train.shape[1]}",
            unique_col_names == dataset.X_train.shape[1],
        ),
        (
            "Missing values (NaN: train / test)",
            f"{train_nans} / {test_nans}",
            train_nans == 0 and test_nans == 0,
        ),
        (
            "Infinite values (Inf: train / test)",
            f"{train_infs} / {test_infs}",
            train_infs == 0 and test_infs == 0,
        ),
        (
            "Feature bounds within [-1, 1] (train)",
            f"[{train_vals.min():.4f}, {train_vals.max():.4f}]",
            bool(train_vals.min() >= -1.0 and train_vals.max() <= 1.0),
        ),
        (
            "Feature bounds within [-1, 1] (test)",
            f"[{test_vals.min():.4f}, {test_vals.max():.4f}]",
            bool(test_vals.min() >= -1.0 and test_vals.max() <= 1.0),
        ),
        (
            "Exact duplicate rows (train / test / combined)",
            f"{train_dup_rows} / {test_dup_rows} / {cross_dup_rows}",
            cross_dup_rows == 0,
        ),
        (
            "Constant (zero-variance) features (train)",
            str(train_zero_var),
            train_zero_var == 0,
        ),
        (
            "Valid activity labels {1..6}",
            f"train={sorted(dataset.y_train.unique().tolist())}, "
            f"test={sorted(dataset.y_test.unique().tolist())}",
            set(dataset.y_train.unique()) == set(range(1, 7))
            and set(dataset.y_test.unique()) == set(range(1, 7)),
        ),
        (
            "Subject-disjoint train/test split",
            f"train={len(train_subjects)}, test={len(test_subjects)}, "
            f"overlap={len(overlap_subjects)}",
            len(train_subjects) == 21
            and len(test_subjects) == 9
            and len(overlap_subjects) == 0,
        ),
    ]

    audit_df = pd.DataFrame(
        [
            {
                "check": name,
                "observed": obs,
                "status": "PASS" if passed else "FAIL",
            }
            for name, obs, passed in checks
        ]
    )

    failed = audit_df.loc[audit_df["status"] == "FAIL", "check"].tolist()
    if failed:
        raise ValueError(f"Dataset validation failed on checks: {failed}")

    return audit_df


def get_subject_cv_splits(
    dataset: HARDataset,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate participant-grouped stratified CV folds on the training set.

    Guarantees that all windows belonging to a given volunteer appear
    exclusively in either the training fold or the validation fold,
    preventing subject identity leakage during hyperparameter tuning.

    Args:
        dataset: Loaded `HARDataset`.
        n_splits: Number of CV folds (default 5, holding out 4-5 unseen
            participants per validation fold).

    Returns:
        List of `(train_indices, val_indices)` integer arrays.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits)
    splits = list(
        splitter.split(
            dataset.X_train,
            dataset.y_train,
            groups=dataset.subject_train,
        )
    )
    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        tr_subs = set(dataset.subject_train.iloc[tr_idx].unique())
        va_subs = set(dataset.subject_train.iloc[va_idx].unique())
        if tr_subs.intersection(va_subs):
            raise ValueError(
                f"Subject leakage detected in CV fold {fold_idx}."
            )
    return splits


def export_prepared_artifacts(
    dataset: HARDataset,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    tables_dir: Path = DEFAULT_TABLES_DIR,
) -> Dict[str, Path]:
    """Save cleaned Parquet datasets and auditable cleaning summary CSVs.

    Args:
        dataset: Validated 561-feature `HARDataset`.
        processed_dir: Output directory for cleaned Parquet files.
        tables_dir: Output directory for report-ready CSV audit tables.

    Returns:
        Dictionary mapping artifact names to output file paths.
    """
    processed_path = Path(processed_dir)
    tables_path = Path(tables_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)

    train_full = dataset.X_train.copy()
    train_full.insert(0, "activity", dataset.y_train_labels.to_numpy())
    train_full.insert(0, "activity_id", dataset.y_train.to_numpy())
    train_full.insert(0, "subject_id", dataset.subject_train.to_numpy())

    test_full = dataset.X_test.copy()
    test_full.insert(0, "activity", dataset.y_test_labels.to_numpy())
    test_full.insert(0, "activity_id", dataset.y_test.to_numpy())
    test_full.insert(0, "subject_id", dataset.subject_test.to_numpy())

    train_parquet = processed_path / "har_train_clean_561.parquet"
    test_parquet = processed_path / "har_test_clean_561.parquet"
    train_dedup_parquet = processed_path / "har_train_dedup_540.parquet"
    test_dedup_parquet = processed_path / "har_test_dedup_540.parquet"

    train_full.to_parquet(train_parquet, index=False)
    test_full.to_parquet(test_parquet, index=False)
    train_full.drop(columns=dataset.exact_duplicate_columns).to_parquet(
        train_dedup_parquet, index=False
    )
    test_full.drop(columns=dataset.exact_duplicate_columns).to_parquet(
        test_dedup_parquet, index=False
    )

    audit_df = validate_dataset(dataset, expect_deduplicated=False)
    dup_df = detect_exact_duplicate_columns(dataset.X_train)

    audit_csv = tables_path / "data_quality_audit.csv"
    metadata_csv = tables_path / "feature_metadata.csv"
    duplicates_csv = tables_path / "exact_duplicate_features.csv"

    audit_df.to_csv(audit_csv, index=False)
    dataset.feature_metadata.to_csv(metadata_csv, index=False)
    dup_df.to_csv(duplicates_csv, index=False)

    return {
        "train_parquet": train_parquet,
        "test_parquet": test_parquet,
        "train_dedup_parquet": train_dedup_parquet,
        "test_dedup_parquet": test_dedup_parquet,
        "audit_csv": audit_csv,
        "metadata_csv": metadata_csv,
        "duplicates_csv": duplicates_csv,
    }


def main() -> None:
    """Run full data preparation, validation, and export pipeline."""
    dataset = load_har_dataset(drop_exact_duplicates=False)
    audit_df = validate_dataset(dataset)
    cv_splits = get_subject_cv_splits(dataset, n_splits=5)
    outputs = export_prepared_artifacts(dataset)

    print("=== UCI HAR Data Preparation & Validation Audit ===")
    print(audit_df.to_string(index=False))
    print(
        f"\nDuplicate raw feature-name collisions fixed: "
        f"{int(dataset.feature_metadata['was_duplicate_name'].sum())} "
        f"columns (42 names x 3 axes)"
    )
    print(
        f"BodyBody naming typos normalized: "
        f"{int(dataset.feature_metadata['had_bodybody_typo'].sum())} columns"
    )
    print(
        f"Exact bit-for-bit duplicate feature columns (train): "
        f"{len(dataset.exact_duplicate_columns)} "
        f"(561 -> {561 - len(dataset.exact_duplicate_columns)} unique)"
    )
    print("\n=== 5-Fold Participant-Grouped CV Summary (Train Only) ===")
    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
        va_subs = sorted(dataset.subject_train.iloc[va_idx].unique().tolist())
        print(
            f"  Fold {fold_idx}: train={len(tr_idx):4d}, "
            f"val={len(va_idx):4d}, val_subjects={va_subs}"
        )
    print("\nSaved prepared artifacts:")
    for key, path in outputs.items():
        print(f"  {key:20s}: {path}")


if __name__ == "__main__":
    main()
