"""Unit tests verifying UCI HAR data preparation and leakage safeguards."""

from __future__ import annotations

import unittest

import numpy as np

from src.data_prep import (
    ACTIVITY_ORDER,
    DEFAULT_DATA_DIR,
    get_subject_cv_splits,
    load_har_dataset,
    validate_dataset,
)


class TestDataPreparation(unittest.TestCase):
    """Verify integrity, cleaning, and subject-disjoint CV invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_har_dataset()

    def test_shapes_and_feature_uniqueness(self) -> None:
        self.assertEqual(self.dataset.X_train.shape, (7352, 540))
        self.assertEqual(self.dataset.X_test.shape, (2947, 540))
        self.assertEqual(len(set(self.dataset.X_train.columns)), 540)
        self.assertEqual(
            list(self.dataset.X_train.columns),
            list(self.dataset.X_test.columns),
        )

    def test_bodybody_typos_and_bands_energy_cleaned(self) -> None:
        cols = list(self.dataset.X_train.columns)
        self.assertFalse(any("BodyBody" in c for c in cols))
        bands_cols = [c for c in cols if "bandsEnergy()" in c]
        self.assertEqual(len(bands_cols), 126)
        self.assertTrue(
            all(c.endswith(("-X", "-Y", "-Z")) for c in bands_cols)
        )

    def test_exact_duplicates_removed(self) -> None:
        removed = self.dataset.exact_duplicate_columns
        self.assertEqual(len(removed), 21)
        self.assertFalse(set(removed) & set(self.dataset.X_train.columns))
        # Every removed column must be a copy of a column that was kept.
        meta = self.dataset.feature_metadata
        kept_twins = meta.loc[meta["is_exact_duplicate"], "duplicate_of"]
        self.assertTrue(kept_twins.isin(self.dataset.X_train.columns).all())
        # No exact duplicates may remain among the kept columns.
        self.assertEqual(int(self.dataset.X_train.T.duplicated().sum()), 0)

    def test_values_match_raw_file(self) -> None:
        raw = np.loadtxt(DEFAULT_DATA_DIR / "train" / "X_train.txt")
        kept_idx = (
            self.dataset.feature_metadata.loc[
                ~self.dataset.feature_metadata["is_exact_duplicate"],
                "raw_index",
            ].to_numpy()
            - 1
        )
        self.assertTrue(
            np.array_equal(raw[:, kept_idx], self.dataset.X_train.to_numpy())
        )

    def test_subject_disjoint_train_test(self) -> None:
        tr_subs = set(self.dataset.subject_train.unique())
        te_subs = set(self.dataset.subject_test.unique())
        self.assertEqual(len(tr_subs), 21)
        self.assertEqual(len(te_subs), 9)
        self.assertEqual(len(tr_subs.intersection(te_subs)), 0)

    def test_activity_labels_complete(self) -> None:
        self.assertEqual(
            set(self.dataset.y_train_labels.unique()), set(ACTIVITY_ORDER)
        )
        self.assertEqual(
            set(self.dataset.y_test_labels.unique()), set(ACTIVITY_ORDER)
        )

    def test_validation_audit_passes(self) -> None:
        audit_df = validate_dataset(self.dataset)
        self.assertTrue((audit_df["status"] == "PASS").all())

    def test_participant_grouped_cv_has_no_leakage(self) -> None:
        splits = get_subject_cv_splits(self.dataset, n_splits=5)
        self.assertEqual(len(splits), 5)
        all_val_indices = []
        for tr_idx, va_idx in splits:
            tr_subs = set(self.dataset.subject_train.iloc[tr_idx].unique())
            va_subs = set(self.dataset.subject_train.iloc[va_idx].unique())
            self.assertEqual(len(tr_subs.intersection(va_subs)), 0)
            all_val_indices.extend(va_idx.tolist())
        self.assertEqual(len(all_val_indices), len(self.dataset.X_train))
        self.assertEqual(
            len(set(all_val_indices)), len(self.dataset.X_train)
        )


if __name__ == "__main__":
    unittest.main()
