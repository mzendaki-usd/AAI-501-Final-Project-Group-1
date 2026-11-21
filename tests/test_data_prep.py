"""Unit tests verifying UCI HAR data preparation and leakage safeguards."""

from __future__ import annotations

import unittest

from src.data_prep import (
    ACTIVITY_ORDER,
    get_subject_cv_splits,
    load_har_dataset,
    validate_dataset,
)


class TestDataPreparation(unittest.TestCase):
    """Verify integrity, cleaning, and subject-disjoint CV invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_561 = load_har_dataset(drop_exact_duplicates=False)
        cls.dataset_540 = load_har_dataset(drop_exact_duplicates=True)

    def test_shapes_and_feature_uniqueness(self) -> None:
        self.assertEqual(self.dataset_561.X_train.shape, (7352, 561))
        self.assertEqual(self.dataset_561.X_test.shape, (2947, 561))
        self.assertEqual(len(set(self.dataset_561.X_train.columns)), 561)
        self.assertEqual(
            list(self.dataset_561.X_train.columns),
            list(self.dataset_561.X_test.columns),
        )

    def test_bodybody_typos_and_bands_energy_cleaned(self) -> None:
        cols = list(self.dataset_561.X_train.columns)
        self.assertFalse(any("BodyBody" in c for c in cols))
        bands_cols = [c for c in cols if "bandsEnergy()" in c]
        self.assertEqual(len(bands_cols), 126)
        self.assertTrue(
            all(c.endswith(("-X", "-Y", "-Z")) for c in bands_cols)
        )

    def test_exact_duplicate_removal(self) -> None:
        self.assertEqual(len(self.dataset_561.exact_duplicate_columns), 21)
        self.assertEqual(self.dataset_540.X_train.shape, (7352, 540))
        self.assertEqual(self.dataset_540.X_test.shape, (2947, 540))

    def test_subject_disjoint_train_test(self) -> None:
        tr_subs = set(self.dataset_561.subject_train.unique())
        te_subs = set(self.dataset_561.subject_test.unique())
        self.assertEqual(len(tr_subs), 21)
        self.assertEqual(len(te_subs), 9)
        self.assertEqual(len(tr_subs.intersection(te_subs)), 0)

    def test_activity_labels_complete(self) -> None:
        self.assertEqual(
            set(self.dataset_561.y_train_labels.unique()),
            set(ACTIVITY_ORDER),
        )
        self.assertEqual(
            set(self.dataset_561.y_test_labels.unique()),
            set(ACTIVITY_ORDER),
        )

    def test_validation_audit_passes(self) -> None:
        audit_df = validate_dataset(self.dataset_561)
        self.assertTrue((audit_df["status"] == "PASS").all())

    def test_participant_grouped_cv_has_no_leakage(self) -> None:
        splits = get_subject_cv_splits(self.dataset_561, n_splits=5)
        self.assertEqual(len(splits), 5)
        all_val_indices = []
        for tr_idx, va_idx in splits:
            tr_subs = set(self.dataset_561.subject_train.iloc[tr_idx].unique())
            va_subs = set(self.dataset_561.subject_train.iloc[va_idx].unique())
            self.assertEqual(len(tr_subs.intersection(va_subs)), 0)
            all_val_indices.extend(va_idx.tolist())
        self.assertEqual(len(all_val_indices), len(self.dataset_561.X_train))
        self.assertEqual(
            len(set(all_val_indices)), len(self.dataset_561.X_train)
        )


if __name__ == "__main__":
    unittest.main()
