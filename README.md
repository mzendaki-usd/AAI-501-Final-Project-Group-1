# AAI-501 Final Project — Group 1: Human Activity Recognition Using Smartphone Sensors

Predicting six human activities (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) from waist-mounted smartphone accelerometer and gyroscope features using the **UCI Human Activity Recognition (HAR) Using Smartphones** dataset.


## Repository Structure

```text
AAI-501-Final-Project-Group-1/
├── Data/
│   ├── train/                   # Raw UCI HAR training split (7,352 windows, 21 subjects)
│   ├── test/                    # Raw UCI HAR held-out test split (2,947 windows, 9 subjects)
│   ├── features.txt             # 561 raw feature names
│   ├── activity_labels.txt      # Activity ID -> label mapping
│   └── processed/               # Generated cleaned Parquet files (gitignored; built via src.data_prep)
├── src/
│   ├── __init__.py
│   ├── data_prep.py             # Reproducible loading, cleaning, validation, and grouped CV splits
│   └── eda.py                   # Publication-grade EDA figures and APA summary tables
├── notebooks/
│   └── 01_data_prep_and_eda.ipynb  # Interactive walkthrough of data cleaning & EDA findings
├── reports/
│   ├── figures/                 # 300-DPI figures for APA 7 report and presentation slides
│   └── tables/                  # CSV audit and statistical summary tables
├── tests/
│   └── test_data_prep.py        # Unit tests for data cleaning and leakage-free CV splits
├── requirements.txt
└── README.md
```

## Setup & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run data preparation, cleaning, integrity audit, and Parquet export
python -m src.data_prep

# 3. Run full EDA (generates reports/figures/*.png and reports/tables/*.csv)
python -m src.eda

# 4. Run automated unit tests
python -m unittest discover -s tests -v
```

### Importing the Shared Data Pipeline in Downstream Models

All modeling scripts and notebooks should import the shared loader and 5-fold participant-grouped cross-validation splitter so every algorithm evaluates on identical unseen-subject folds without data leakage:

```python
from src.data_prep import get_subject_cv_splits, load_har_dataset

# Returns the cleaned 540-feature dataset (21 exact duplicate columns removed)
dataset = load_har_dataset()
cv_splits = get_subject_cv_splits(dataset, n_splits=5)
```

## Phase 1 Summary: Data Preparation, Cleaning & EDA Highlights

1. **Leakage-Safe Integrity Audit**: Verified 10,299 windows (7,352 train / 2,947 test), 0 missing/infinite values, 0 duplicate rows, strict `[-1, 1]` bounds, and strict **subject disjointness** (21 training vs. 9 held-out test participants). All exploratory statistics, correlations, ANOVA rankings, and PCA projections are computed exclusively on the training set.
2. **Real-World Feature Cleaning**:
   - **84 duplicate feature-name collisions resolved**: 42 `bandsEnergy()` features repeated across 3 blocks (`fBodyAcc`, `fBodyAccJerk`, `fBodyGyro`, 126 columns total) were disambiguated with `-X`, `-Y`, and `-Z` suffixes.
   - **39 naming typos normalized**: `BodyBody` prefixes standardized to `Body` (zero name collisions).
   - **21 exact duplicate columns removed (`561 -> 540` features)**: Detected strictly on `X_train`, 13 `tGravityAccMag-*` columns identically replicate `tBodyAccMag-*` and 8 `sma()` magnitude columns equal `mean()` mathematically. Removing them loses zero information and prevents diluted feature importance in Random Forest.
3. **Key EDA Insights Driving Modeling (540 Cleaned Features, Train Only)**:
   - **Scale heterogeneity & skewness**: Despite `[-1, 1]` bounding, training standard deviations span an **18.4×** range (`0.041` to `0.752`) and **50.6%** (`273 / 540`) of features have `|skewness| > 1`, motivating fold-fitted `StandardScaler` inside `scikit-learn` `Pipeline`s for Logistic Regression and PCA/K-Means.
   - **Severe multicollinearity**: **367 of 540 features (68.0%)** participate in at least one pair with `|r| >= 0.95` (1,746 pairs), reinforcing regularized Logistic Regression, PCA compression (**103 PCs** retain 95% standardized variance), and reduced-feature Random Forest experiments.
   - **Macro separation vs. `SITTING`/`STANDING` overlap**: Dynamic vs. Static centroids sit **27.1–37.6** Euclidean units apart (cleanly separated along PC1, which explains **49.8%** of standardized variance), whereas `SITTING` vs. `STANDING` are only **4.05** units apart due to participant-specific waist-mounting orientation shifts (`tGravityAcc-mean()-Y`).

## Code Style

All Python modules adhere strictly to **PEP 8** (79-character maximum line length, docstrings, type annotations, and clean modular structure).

## Dataset Reference (APA 7)

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. In *Proceedings of the 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN)* (pp. 437–442). i6doc.com. https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human activity recognition using smartphones* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K
